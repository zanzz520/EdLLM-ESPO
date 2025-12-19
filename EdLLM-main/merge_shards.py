#!/usr/bin/env python
"""
合并分布式预处理的数据分片

在所有分片处理完成后，在任意一台机器上运行此脚本合并结果。

使用方法:
    python merge_shards.py --input_dir /shared/data/shards --output_path /shared/data/mixed_custom_200gb
"""

import argparse
import glob
import json
import os

import datasets

import utils

LOGGER = utils.get_logger(__name__)


def merge_shards(input_dir: str, output_path: str, cleanup: bool = False):
    """
    合并所有数据分片

    Args:
        input_dir: 分片目录
        output_path: 合并后的输出路径
        cleanup: 是否删除原始分片
    """

    # 查找所有分片
    shard_dirs = sorted(glob.glob(os.path.join(input_dir, 'shard_*')))

    if not shard_dirs:
        LOGGER.error(f"在 {input_dir} 中未找到任何分片")
        return None

    LOGGER.info("=" * 60)
    LOGGER.info(f"合并数据分片")
    LOGGER.info("=" * 60)
    LOGGER.info(f"分片目录: {input_dir}")
    LOGGER.info(f"找到 {len(shard_dirs)} 个分片")

    # 验证分片完整性
    expected_shards = None
    total_sequences = 0
    shard_info = []

    for shard_dir in shard_dirs:
        meta_path = os.path.join(shard_dir, 'shard_meta.json')
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            shard_info.append(meta)
            total_sequences += meta['num_sequences']

            if expected_shards is None:
                expected_shards = meta['total_shards']
            elif expected_shards != meta['total_shards']:
                LOGGER.warning(f"分片元信息不一致: {shard_dir}")
        else:
            LOGGER.warning(f"分片 {shard_dir} 缺少元信息文件")

    if expected_shards and len(shard_dirs) != expected_shards:
        LOGGER.warning(f"分片不完整: 期望 {expected_shards} 个，实际 {len(shard_dirs)} 个")
        missing = set(range(expected_shards)) - set(s['shard_id'] for s in shard_info)
        if missing:
            LOGGER.warning(f"缺少的分片: {sorted(missing)}")

    # 打印分片信息
    LOGGER.info("\n分片详情:")
    for info in sorted(shard_info, key=lambda x: x['shard_id']):
        LOGGER.info(f"  Shard {info['shard_id']}: {info['num_sequences']:,} 条序列")
    LOGGER.info(f"预计总序列数: {total_sequences:,}")

    # 加载并合并所有分片
    LOGGER.info("\n开始加载分片...")
    all_shards = []

    for i, shard_dir in enumerate(shard_dirs):
        LOGGER.info(f"加载分片 {i+1}/{len(shard_dirs)}: {shard_dir}")
        try:
            shard = datasets.load_from_disk(shard_dir)
            all_shards.append(shard)
            LOGGER.info(f"  -> {len(shard):,} 条序列")
        except Exception as e:
            LOGGER.error(f"加载分片失败 {shard_dir}: {e}")

    if not all_shards:
        LOGGER.error("没有成功加载任何分片")
        return None

    # 合并
    LOGGER.info(f"\n合并 {len(all_shards)} 个分片...")
    merged = datasets.concatenate_datasets(all_shards)

    # 最终 shuffle 确保数据混合均匀
    LOGGER.info("最终 shuffle...")
    merged = merged.shuffle(seed=42)

    # 保存
    LOGGER.info(f"保存到: {output_path}")
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    merged.save_to_disk(output_path)

    # 保存元信息
    final_meta = {
        'num_sequences': len(merged),
        'num_shards_merged': len(all_shards),
        'shard_details': shard_info,
    }
    with open(os.path.join(output_path, 'merge_meta.json'), 'w') as f:
        json.dump(final_meta, f, indent=2)

    # 清理原始分片（可选）
    if cleanup:
        LOGGER.info("\n清理原始分片...")
        import shutil
        for shard_dir in shard_dirs:
            shutil.rmtree(shard_dir)
            LOGGER.info(f"  删除: {shard_dir}")

    LOGGER.info("=" * 60)
    LOGGER.info("合并完成!")
    LOGGER.info(f"输出路径: {output_path}")
    LOGGER.info(f"总序列数: {len(merged):,}")
    LOGGER.info("=" * 60)

    return merged


def verify_merged_dataset(output_path: str, tokenizer_path: str = None):
    """验证合并后的数据集"""

    LOGGER.info(f"\n验证数据集: {output_path}")

    dataset = datasets.load_from_disk(output_path)
    LOGGER.info(f"总样本数: {len(dataset):,}")
    LOGGER.info(f"列名: {dataset.column_names}")

    # 检查样本
    sample = dataset[0]
    LOGGER.info(f"样本 0 的 input_ids 长度: {len(sample['input_ids'])}")

    if tokenizer_path:
        from transformers import GPT2TokenizerFast
        tokenizer = GPT2TokenizerFast(
            vocab_file=f'{tokenizer_path}/vocab.json',
            merges_file=f'{tokenizer_path}/merges.txt',
        )
        text = tokenizer.decode(sample['input_ids'][:100])
        LOGGER.info(f"样本 0 解码 (前100 tokens): {text[:200]}...")

    return dataset


def main():
    parser = argparse.ArgumentParser(description='合并分布式预处理的数据分片')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='分片目录')
    parser.add_argument('--output_path', type=str, required=True,
                        help='合并后的输出路径')
    parser.add_argument('--cleanup', action='store_true',
                        help='合并后删除原始分片')
    parser.add_argument('--verify', action='store_true',
                        help='验证合并后的数据集')
    parser.add_argument('--tokenizer_path', type=str,
                        default='/workspace/diffusionLLM/SEDDcoder_tokenizer',
                        help='tokenizer 路径 (用于验证)')

    args = parser.parse_args()

    merged = merge_shards(
        input_dir=args.input_dir,
        output_path=args.output_path,
        cleanup=args.cleanup,
    )

    if merged and args.verify:
        verify_merged_dataset(args.output_path, args.tokenizer_path)


if __name__ == '__main__':
    main()
