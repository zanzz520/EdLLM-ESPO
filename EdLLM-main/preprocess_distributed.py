#!/usr/bin/env python
"""
分布式数据预处理脚本

在多台机器上并行处理 80GB 数据，每台机器处理一个分片。

使用方法:
    # 机器 0
    python preprocess_distributed.py --shard_id 0 --total_shards 4 --total_size_gb 80

    # 机器 1
    python preprocess_distributed.py --shard_id 1 --total_shards 4 --total_size_gb 80

    # ... 以此类推
"""

import argparse
import gc
import itertools
import os
import sys

import datasets
import tokenizers
import torch
import transformers
from transformers import GPT2TokenizerFast

import utils

LOGGER = utils.get_logger(__name__)


# ================= 工具函数 =================

def extract_text_from_sample(sample):
    """智能提取样本中的文本内容"""
    text_cols = ["content", "text", "body", "code", "response"]
    for col in text_cols:
        if col in sample and isinstance(sample[col], str) and len(sample[col]) > 0:
            return sample[col]

    if "question" in sample and "answer" in sample:
        q = sample.get("question", "")
        a = sample.get("answer", "")
        return f"Question:\n{q}\n\nAnswer:\n{a}"

    return None


def create_byte_sampled_dataset(dataset, target_bytes, min_text_length=20, dataset_name="unknown"):
    """按字节采样数据集"""
    samples = []
    current_bytes = 0
    debug_printed = False

    for sample in dataset:
        if not debug_printed:
            LOGGER.info(f"[{dataset_name}] 样本类型: {type(sample)}")
            if isinstance(sample, dict):
                LOGGER.info(f"[{dataset_name}] 样本列名: {list(sample.keys())}")
            debug_printed = True

        if isinstance(sample, str):
            text = sample
            new_sample = {'text': text}
        elif isinstance(sample, dict):
            text = extract_text_from_sample(sample)
            if text is None:
                continue
            new_sample = dict(sample)
            new_sample['text'] = text
        else:
            continue

        if len(text) < min_text_length:
            continue

        samples.append(new_sample)
        current_bytes += len(text.encode('utf-8'))

        # 每 10GB 打印一次进度
        if current_bytes % (10 * 1024**3) < len(text.encode('utf-8')):
            LOGGER.info(f"[{dataset_name}] 已采样: {current_bytes / 1024**3:.2f} GB, {len(samples)} 条")

        if current_bytes >= target_bytes:
            break

    LOGGER.info(f"[{dataset_name}] 采样完成: {current_bytes / 1024**3:.2f} GB, {len(samples)} 条")
    return datasets.Dataset.from_list(samples)


def process_in_batches(dataset, tokenizer, block_size, cache_dir, shard_id, num_proc=16, batch_size=200000):
    """分批处理数据集，避免内存溢出"""

    total_samples = len(dataset)
    num_batches = (total_samples + batch_size - 1) // batch_size
    batch_dir = os.path.join(cache_dir, f'shard_{shard_id:04d}_batches')
    os.makedirs(batch_dir, exist_ok=True)

    EOS = tokenizer.encode(tokenizer.eos_token)[0]
    BOS = tokenizer.encode(tokenizer.bos_token)[0]

    def preprocess_and_tokenize_batch(example):
        text = example['text']
        tokenizer.padding_side = 'right'
        tokenizer.truncation_side = 'right'
        tokens = tokenizer(text,
                           add_special_tokens=False,
                           return_attention_mask=False,
                           return_token_type_ids=False)
        tokens = {'input_ids': [t + [EOS] for t in tokens['input_ids']]}
        return tokens

    def group_texts_batch(examples):
        concatenated_examples = list(itertools.chain(*examples['input_ids']))
        total_length = len(concatenated_examples)
        new_block_size = block_size - 2
        total_length = (total_length // new_block_size) * new_block_size
        result = {}
        _values = []
        _attn_masks = []
        for i in range(0, total_length, new_block_size):
            _values.append([BOS] + concatenated_examples[i:i + new_block_size] + [EOS])
            _attn_masks.append(torch.ones(block_size))
        result['input_ids'] = _values
        result['attention_mask'] = _attn_masks
        return result

    batch_paths = []

    for batch_idx in range(num_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, total_samples)
        batch_path = os.path.join(batch_dir, f'batch_{batch_idx:04d}')

        if os.path.exists(batch_path):
            LOGGER.info(f"批次 {batch_idx+1}/{num_batches} 已存在，跳过")
            batch_paths.append(batch_path)
            continue

        LOGGER.info(f"处理批次 {batch_idx+1}/{num_batches}: 样本 {start:,}-{end:,}")

        batch_data = dataset.select(range(start, end))
        all_columns = batch_data.column_names

        batch_tokenized = batch_data.map(
            preprocess_and_tokenize_batch,
            batched=True,
            num_proc=num_proc,
            remove_columns=all_columns,
            desc=f'Tokenizing batch {batch_idx+1}'
        )

        batch_grouped = batch_tokenized.map(
            group_texts_batch,
            batched=True,
            num_proc=num_proc,
            remove_columns=['input_ids'],
            desc=f'Grouping batch {batch_idx+1}'
        )

        batch_grouped.save_to_disk(batch_path)
        batch_paths.append(batch_path)

        LOGGER.info(f"批次 {batch_idx+1} 完成: {len(batch_grouped):,} 条序列")

        del batch_data, batch_tokenized, batch_grouped
        gc.collect()

    # 合并所有批次
    LOGGER.info(f"合并 {len(batch_paths)} 个批次...")
    all_batches = [datasets.load_from_disk(p) for p in batch_paths]
    final_dataset = datasets.concatenate_datasets(all_batches)
    LOGGER.info(f"合并完成: 共 {len(final_dataset):,} 条序列")

    return final_dataset


# ================= 主处理函数 =================

def process_shard(
    shard_id: int,
    total_shards: int,
    total_size_gb: float,
    block_size: int,
    cache_dir: str,
    output_dir: str,
    tokenizer_path: str,
    num_proc: int = 16,
    batch_size: int = 200000,
):
    """
    处理单个数据分片

    Args:
        shard_id: 当前分片 ID (0, 1, 2, ...)
        total_shards: 总分片数
        total_size_gb: 总数据大小 (GB)
        block_size: 序列长度
        cache_dir: HuggingFace 缓存目录
        output_dir: 输出目录 (需要共享存储)
        tokenizer_path: tokenizer 路径
        num_proc: 并行进程数
        batch_size: 每批处理的样本数
    """

    # 加载 tokenizer (与 dataloader.py 中 get_tokenizer 保持一致)
    LOGGER.info(f"加载 tokenizer: {tokenizer_path}")
    tokenizer = GPT2TokenizerFast(
        vocab_file=f'{tokenizer_path}/vocab.json',
        merges_file=f'{tokenizer_path}/merges.txt',
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        unk_token="<|endoftext|>",
        pad_token="<pad>",
        mask_token="<mask>",
        add_prefix_space=False,
        additional_special_tokens=["<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>"],
    )
    LOGGER.info(f"[Custom Tokenizer] vocab_size: {tokenizer.vocab_size}")

    # 设置 post_processor (与 dataloader.py 保持一致)
    tokenizer._tokenizer.post_processor = tokenizers.processors.BertProcessing(
        (tokenizer.bos_token, tokenizer.bos_token_id),
        (tokenizer.eos_token, tokenizer.eos_token_id)
    )

    # 数据集配比
    RATIOS = {
        'code': 0.70,      # 70%
        'math': 0.10,      # 10%
        'fineweb': 0.15,   # 15%
        'skypile': 0.05,   # 5%
    }

    # 每台机器处理的目标字节数
    shard_size_bytes = int(total_size_gb * 1024**3 / total_shards)
    target_bytes = {k: int(v * shard_size_bytes) for k, v in RATIOS.items()}

    LOGGER.info("=" * 60)
    LOGGER.info(f"分布式数据预处理 - Shard {shard_id}/{total_shards}")
    LOGGER.info("=" * 60)
    LOGGER.info(f"总数据大小: {total_size_gb} GB")
    LOGGER.info(f"本机目标大小: {shard_size_bytes / 1024**3:.2f} GB")
    LOGGER.info(f"序列长度: {block_size}")
    for k, v in target_bytes.items():
        LOGGER.info(f"  {k}: {v / 1024**3:.2f} GB ({RATIOS[k]*100:.0f}%)")

    # 使用不同的 seed 确保每台机器采样不同的数据
    # 关键：通过 skip 跳过前面分片的数据
    base_seed = 42

    all_datasets = []

    # ===== 1. swallow-code (70%) =====
    LOGGER.info(f"\n[1/4] 加载 swallow-code...")
    try:
        ds_code_raw = datasets.load_dataset(
            'tokyotech-llm/swallow-code',
            name='swallow-code',
            cache_dir=cache_dir,
            streaming=True,
        )
        if hasattr(ds_code_raw, 'keys'):
            ds_code_raw = ds_code_raw['train']

        # 使用固定 seed shuffle，然后 skip 前面分片的数据
        ds_code_raw = ds_code_raw.shuffle(buffer_size=100000, seed=base_seed)

        # 跳过前面分片的数据量（估算）
        skip_bytes = shard_id * target_bytes['code']
        if skip_bytes > 0:
            LOGGER.info(f"跳过前 {skip_bytes / 1024**3:.2f} GB 数据...")
            skipped = 0
            for sample in ds_code_raw:
                text = extract_text_from_sample(sample)
                if text:
                    skipped += len(text.encode('utf-8'))
                if skipped >= skip_bytes:
                    break

        ds_code = create_byte_sampled_dataset(
            ds_code_raw, target_bytes['code'],
            dataset_name=f'swallow-code-shard{shard_id}'
        )
        all_datasets.append(ds_code)
    except Exception as e:
        LOGGER.error(f"加载 swallow-code 失败: {e}")

    # ===== 2. swallow-math (10%) =====
    LOGGER.info(f"\n[2/4] 加载 swallow-math...")
    try:
        ds_math_raw = datasets.load_dataset(
            'tokyotech-llm/swallow-math',
            name='default',
            cache_dir=cache_dir,
            streaming=True,
        )
        if hasattr(ds_math_raw, 'keys'):
            ds_math_raw = ds_math_raw['train']

        ds_math_raw = ds_math_raw.shuffle(buffer_size=100000, seed=base_seed)

        skip_bytes = shard_id * target_bytes['math']
        if skip_bytes > 0:
            LOGGER.info(f"跳过前 {skip_bytes / 1024**3:.2f} GB 数据...")
            skipped = 0
            for sample in ds_math_raw:
                text = extract_text_from_sample(sample)
                if text:
                    skipped += len(text.encode('utf-8'))
                if skipped >= skip_bytes:
                    break

        ds_math = create_byte_sampled_dataset(
            ds_math_raw, target_bytes['math'],
            dataset_name=f'swallow-math-shard{shard_id}'
        )
        all_datasets.append(ds_math)
    except Exception as e:
        LOGGER.error(f"加载 swallow-math 失败: {e}")

    # ===== 3. fineweb-edu (15%) =====
    LOGGER.info(f"\n[3/4] 加载 fineweb-edu...")
    try:
        ds_fineweb_raw = datasets.load_dataset(
            'HuggingFaceFW/fineweb-edu',
            name='sample-10BT',
            cache_dir=cache_dir,
            streaming=True,
        )
        if hasattr(ds_fineweb_raw, 'keys'):
            ds_fineweb_raw = ds_fineweb_raw['train']

        ds_fineweb_raw = ds_fineweb_raw.shuffle(buffer_size=100000, seed=base_seed)

        skip_bytes = shard_id * target_bytes['fineweb']
        if skip_bytes > 0:
            LOGGER.info(f"跳过前 {skip_bytes / 1024**3:.2f} GB 数据...")
            skipped = 0
            for sample in ds_fineweb_raw:
                text = extract_text_from_sample(sample)
                if text:
                    skipped += len(text.encode('utf-8'))
                if skipped >= skip_bytes:
                    break

        ds_fineweb = create_byte_sampled_dataset(
            ds_fineweb_raw, target_bytes['fineweb'],
            dataset_name=f'fineweb-edu-shard{shard_id}'
        )
        all_datasets.append(ds_fineweb)
    except Exception as e:
        LOGGER.error(f"加载 fineweb-edu 失败: {e}")

    # ===== 4. skypile (5%) =====
    LOGGER.info(f"\n[4/4] 加载 skypile...")
    try:
        ds_skypile_raw = datasets.load_dataset(
            'Skywork/SkyPile-150B',
            cache_dir=cache_dir,
            streaming=True,
        )
        if hasattr(ds_skypile_raw, 'keys'):
            ds_skypile_raw = ds_skypile_raw['train']

        ds_skypile_raw = ds_skypile_raw.shuffle(buffer_size=100000, seed=base_seed)

        skip_bytes = shard_id * target_bytes['skypile']
        if skip_bytes > 0:
            LOGGER.info(f"跳过前 {skip_bytes / 1024**3:.2f} GB 数据...")
            skipped = 0
            for sample in ds_skypile_raw:
                text = extract_text_from_sample(sample)
                if text:
                    skipped += len(text.encode('utf-8'))
                if skipped >= skip_bytes:
                    break

        ds_skypile = create_byte_sampled_dataset(
            ds_skypile_raw, target_bytes['skypile'],
            dataset_name=f'skypile-shard{shard_id}'
        )
        all_datasets.append(ds_skypile)
    except Exception as e:
        LOGGER.error(f"加载 skypile 失败: {e}")

    # 合并本机所有数据源
    if not all_datasets:
        LOGGER.error("没有成功加载任何数据集！")
        return None

    LOGGER.info(f"\n合并 {len(all_datasets)} 个数据源...")
    dataset = datasets.concatenate_datasets(all_datasets)
    dataset = dataset.shuffle(seed=base_seed + shard_id)

    LOGGER.info(f"本机原始数据: {len(dataset)} 条")

    # Tokenize 和 group
    LOGGER.info("\n开始 tokenize 和 group...")
    chunked = process_in_batches(
        dataset=dataset,
        tokenizer=tokenizer,
        block_size=block_size,
        cache_dir=cache_dir,
        shard_id=shard_id,
        num_proc=num_proc,
        batch_size=batch_size
    )

    # 保存本机结果到共享存储
    os.makedirs(output_dir, exist_ok=True)
    shard_path = os.path.join(output_dir, f'shard_{shard_id:04d}')
    chunked.save_to_disk(shard_path)

    # 保存元信息
    meta = {
        'shard_id': shard_id,
        'total_shards': total_shards,
        'num_sequences': len(chunked),
        'block_size': block_size,
    }
    import json
    with open(os.path.join(shard_path, 'shard_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    LOGGER.info("=" * 60)
    LOGGER.info(f"Shard {shard_id} 处理完成!")
    LOGGER.info(f"输出路径: {shard_path}")
    LOGGER.info(f"序列数量: {len(chunked):,}")
    LOGGER.info("=" * 60)

    return shard_path


def main():
    parser = argparse.ArgumentParser(description='分布式数据预处理')
    parser.add_argument('--shard_id', type=int, required=True,
                        help='当前分片 ID (从 0 开始)')
    parser.add_argument('--total_shards', type=int, required=True,
                        help='总分片数 (机器数)')
    parser.add_argument('--total_size_gb', type=float, default=200,
                        help='总数据大小 (GB)')
    parser.add_argument('--block_size', type=int, default=1024,
                        help='序列长度')
    parser.add_argument('--cache_dir', type=str, default='/workspace/diffusionLLM/data',
                        help='HuggingFace 缓存目录')
    parser.add_argument('--output_dir', type=str, default='/workspace/diffusionLLM/data/shards',
                        help='输出目录 (共享存储)')
    parser.add_argument('--tokenizer_path', type=str,
                        default='/workspace/diffusionLLM/SEDDcoder_tokenizer',
                        help='tokenizer 路径')
    parser.add_argument('--num_proc', type=int, default=16,
                        help='并行进程数')
    parser.add_argument('--batch_size', type=int, default=200000,
                        help='每批处理的样本数')

    # HuggingFace 上传参数
    parser.add_argument('--upload', action='store_true',
                        help='处理完成后上传到 HuggingFace Hub')
    parser.add_argument('--repo_id', type=str,
                        help='HuggingFace repo ID (格式: username/dataset-name)')
    parser.add_argument('--hf_token', type=str,
                        help='HuggingFace token (也可以用 HF_TOKEN 环境变量)')
    parser.add_argument('--private', action='store_true', default=True,
                        help='设为私有仓库 (默认: True)')

    args = parser.parse_args()

    # 验证参数
    if args.shard_id < 0 or args.shard_id >= args.total_shards:
        print(f"错误: shard_id 必须在 [0, {args.total_shards-1}] 范围内")
        sys.exit(1)

    if args.upload and not args.repo_id:
        print("错误: --upload 需要指定 --repo_id")
        sys.exit(1)

    shard_path = process_shard(
        shard_id=args.shard_id,
        total_shards=args.total_shards,
        total_size_gb=args.total_size_gb,
        block_size=args.block_size,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        tokenizer_path=args.tokenizer_path,
        num_proc=args.num_proc,
        batch_size=args.batch_size,
    )

    # 上传到 HuggingFace
    if args.upload and shard_path:
        LOGGER.info("\n" + "=" * 60)
        LOGGER.info("上传分片到 HuggingFace Hub")
        LOGGER.info("=" * 60)

        from upload_to_hf import upload_shard
        from huggingface_hub import login

        # 登录
        token = args.hf_token or os.environ.get('HF_TOKEN')
        if token:
            login(token=token)

        upload_shard(
            shard_path=shard_path,
            repo_id=args.repo_id,
            shard_id=args.shard_id,
            private=args.private,
        )


if __name__ == '__main__':
    main()
