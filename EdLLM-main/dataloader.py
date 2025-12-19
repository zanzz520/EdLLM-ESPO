import functools
import itertools
import json
import math
import os
import re
import shutil
import typing
import urllib
import zipfile

import datasets
import fsspec
import requests
import tokenizers
import torch
import transformers

import utils

LOGGER = utils.get_logger(__name__)


# ================= 按字节采样工具函数 =================

def extract_text_from_sample(sample):
    """智能提取样本中的文本内容"""
    # 1. 优先查找单一文本列 (按优先级排序)
    text_cols = ["content", "text", "body", "code", "response"]
    for col in text_cols:
        if col in sample and isinstance(sample[col], str) and len(sample[col]) > 0:
            return sample[col]

    # 2. 特殊处理：数学问答对
    if "question" in sample and "answer" in sample:
        q = sample.get("question", "")
        a = sample.get("answer", "")
        return f"Question:\n{q}\n\nAnswer:\n{a}"

    return None


def sample_dataset_by_bytes(dataset, target_bytes, min_text_length=20):
    """
    按字节大小采样数据集（流式处理）

    Args:
        dataset: HuggingFace 数据集（支持流式）
        target_bytes: 目标字节数
        min_text_length: 最小文本长度过滤

    Returns:
        采样后的数据集生成器
    """
    current_bytes = 0

    for sample in dataset:
        text = extract_text_from_sample(sample)

        # 过滤无效或太短的文本
        if text is None or len(text) < min_text_length:
            continue

        # 统一文本字段名为 'text'
        if 'text' not in sample:
            sample = dict(sample)
            sample['text'] = text

        yield sample

        current_bytes += len(text.encode('utf-8'))
        if current_bytes >= target_bytes:
            break


def create_byte_sampled_dataset(dataset, target_bytes, min_text_length=20, dataset_name="unknown"):
    """
    创建按字节采样的数据集（非流式，返回 Dataset 对象）

    Args:
        dataset: HuggingFace 数据集
        target_bytes: 目标字节数
        min_text_length: 最小文本长度过滤
        dataset_name: 数据集名称（用于日志）

    Returns:
        datasets.Dataset 对象
    """
    samples = []
    current_bytes = 0
    debug_printed = False

    for sample in dataset:
        # 调试：打印第一个样本的类型和内容
        if not debug_printed:
            LOGGER.info(f"[{dataset_name}] 样本类型: {type(sample)}")
            if isinstance(sample, dict):
                LOGGER.info(f"[{dataset_name}] 样本列名: {list(sample.keys())}")
            else:
                LOGGER.info(f"[{dataset_name}] 样本预览: {str(sample)[:200]}...")
            debug_printed = True

        # 处理不同类型的样本
        if isinstance(sample, str):
            # 数据集直接返回字符串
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
        if current_bytes >= target_bytes:
            break

    LOGGER.info(f"[{dataset_name}] 采样完成: {current_bytes / 1024**3:.2f} GB, {len(samples)} 条")
    return datasets.Dataset.from_list(samples)


def print_dataset_samples(dataset, tokenizer=None, num_samples=3, name="Dataset"):
    """
    打印数据集的前N条和后N条样本

    Args:
        dataset: HuggingFace 数据集
        tokenizer: 可选，用于解码 token
        num_samples: 打印的样本数量
        name: 数据集名称
    """
    total = len(dataset)
    LOGGER.info(f"\n{'='*60}")
    LOGGER.info(f"📊 {name} 样本预览 (共 {total} 条)")
    LOGGER.info(f"{'='*60}")

    # 打印前 N 条
    LOGGER.info(f"\n🔹 前 {num_samples} 条样本:")
    LOGGER.info("-" * 40)
    for i in range(min(num_samples, total)):
        sample = dataset[i]
        if 'text' in sample:
            text = sample['text'][:500]  # 截断显示
            LOGGER.info(f"[{i+1}] {text}{'...' if len(sample['text']) > 500 else ''}\n")
        elif 'input_ids' in sample:
            if tokenizer:
                tokens = sample['input_ids'][:100]  # 前100个token
                text = tokenizer.decode(tokens)
                LOGGER.info(f"[{i+1}] (tokens) {text}...\n")
            else:
                LOGGER.info(f"[{i+1}] input_ids: {sample['input_ids'][:50]}...\n")

    # 打印后 N 条
    if total > num_samples * 2:
        LOGGER.info(f"\n🔹 后 {num_samples} 条样本:")
        LOGGER.info("-" * 40)
        for i in range(max(0, total - num_samples), total):
            sample = dataset[i]
            if 'text' in sample:
                text = sample['text'][:500]
                LOGGER.info(f"[{i+1}] {text}{'...' if len(sample['text']) > 500 else ''}\n")
            elif 'input_ids' in sample:
                if tokenizer:
                    tokens = sample['input_ids'][:100]
                    text = tokenizer.decode(tokens)
                    LOGGER.info(f"[{i+1}] (tokens) {text}...\n")
                else:
                    LOGGER.info(f"[{i+1}] input_ids: {sample['input_ids'][:50]}...\n")

    LOGGER.info(f"{'='*60}\n")


# ================= 分批处理函数（避免内存溢出）=================

def process_mixed_custom_in_batches(
    dataset, tokenizer, block_size, cache_dir, num_proc=16, batch_size=200000
):
    """
    分批处理 mixed-custom 数据集，避免内存溢出

    Args:
        dataset: 原始文本数据集
        tokenizer: tokenizer
        block_size: 序列长度
        cache_dir: 缓存目录
        num_proc: 并行进程数
        batch_size: 每批处理的样本数

    Returns:
        处理完成的 chunked dataset
    """
    import gc

    total_samples = len(dataset)
    num_batches = (total_samples + batch_size - 1) // batch_size
    batch_dir = os.path.join(cache_dir, 'mixed_custom_batches')

    # 创建批次目录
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
        import itertools
        concatenated_examples = list(itertools.chain(*examples['input_ids']))
        total_length = len(concatenated_examples)
        new_block_size = block_size - 2
        total_length = (total_length // new_block_size) * new_block_size
        result = {}
        _values = []
        _attn_masks = []
        for i in range(0, total_length, new_block_size):
            _values.append(
                [BOS] + concatenated_examples[i:i + new_block_size] + [EOS])
            _attn_masks.append(torch.ones(block_size))
        result['input_ids'] = _values
        result['attention_mask'] = _attn_masks
        return result

    batch_paths = []

    for batch_idx in range(num_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, total_samples)
        batch_path = os.path.join(batch_dir, f'batch_{batch_idx:04d}')

        # 检查是否已处理过该批次
        if os.path.exists(batch_path):
            LOGGER.info(f"批次 {batch_idx+1}/{num_batches} 已存在，跳过")
            batch_paths.append(batch_path)
            continue

        LOGGER.info(f"处理批次 {batch_idx+1}/{num_batches}: 样本 {start:,}-{end:,}")

        # 提取当前批次
        batch_data = dataset.select(range(start, end))

        # 获取所有列名（不同数据集可能有不同的列）
        all_columns = batch_data.column_names

        # Tokenize（移除所有原始列，只保留 input_ids）
        batch_tokenized = batch_data.map(
            preprocess_and_tokenize_batch,
            batched=True,
            num_proc=num_proc,
            remove_columns=all_columns,
            desc=f'Tokenizing batch {batch_idx+1}'
        )

        # Group texts
        batch_grouped = batch_tokenized.map(
            group_texts_batch,
            batched=True,
            num_proc=num_proc,
            remove_columns=['input_ids'],
            desc=f'Grouping batch {batch_idx+1}'
        )

        # 保存到磁盘
        batch_grouped.save_to_disk(batch_path)
        batch_paths.append(batch_path)

        LOGGER.info(f"批次 {batch_idx+1} 完成: {len(batch_grouped):,} 条序列，已保存")

        # 释放内存
        del batch_data, batch_tokenized, batch_grouped
        gc.collect()

    # 合并所有批次
    LOGGER.info(f"\n合并 {len(batch_paths)} 个批次...")
    all_batches = []
    for p in batch_paths:
        all_batches.append(datasets.load_from_disk(p))

    final_dataset = datasets.concatenate_datasets(all_batches)
    LOGGER.info(f"合并完成: 共 {len(final_dataset):,} 条序列")

    # 清理批次文件（可选，注释掉以保留用于断点续传）
    # import shutil
    # shutil.rmtree(batch_dir)

    return final_dataset


def wt_detokenizer(string):
  # contractions
  string = string.replace("s '", "s'")
  string = re.sub(r"/' [0-9]/", r"/'[0-9]/", string)
  # number separators
  string = string.replace(" @-@ ", "-")
  string = string.replace(" @,@ ", ",")
  string = string.replace(" @.@ ", ".")
  # punctuation
  string = string.replace(" : ", ": ")
  string = string.replace(" ; ", "; ")
  string = string.replace(" . ", ". ")
  string = string.replace(" ! ", "! ")
  string = string.replace(" ? ", "? ")
  string = string.replace(" , ", ", ")
  # double brackets
  string = re.sub(r"\(\s*([^\)]*?)\s*\)", r"(\1)", string)
  string = re.sub(r"\[\s*([^\]]*?)\s*\]", r"[\1]", string)
  string = re.sub(r"{\s*([^}]*?)\s*}", r"{\1}", string)
  string = re.sub(r"\"\s*([^\"]*?)\s*\"", r'"\1"', string)
  string = re.sub(r"'\s*([^']*?)\s*'", r"'\1'", string)
  # miscellaneous
  string = string.replace("= = = =", "====")
  string = string.replace("= = =", "===")
  string = string.replace("= =", "==")
  string = string.replace(" " + chr(176) + " ", chr(176))
  string = string.replace(" \n", "\n")
  string = string.replace("\n ", "\n")
  string = string.replace(" N ", " 1 ")
  string = string.replace(" 's", "'s")
  return string


def ptb_detokenizer(x):
  x = x.replace(" 's", "'s")
  x = x.replace("s ' ", "s' ")
  x = x.replace(" n't", "n't")
  x = x.replace(" \n ", "\n")
  x = x.replace("\\/", "/")
  for _ in range(10):
      x = x.replace(" N ", " 1 ")
  x = x.replace("$ 1", "$1")
  x = x.replace("# 1", "#1")
  x = x.replace("<unk>", "?")
  return x


def lm1b_detokenizer(x):
  x = x.replace('http : / / ', 'http://')
  x = x.replace('https : / / ', 'https://')
  x = re.sub(r' \'(\w+)', r"'\1", x)
  x = re.sub(r' (\w+) \. ', r' \1. ', x)
  x = re.sub(r' (\w+) \.$', r' \1.', x)
  x = x.replace(' ? ', '? ')
  x = re.sub(r' \?$', '?', x)
  x = x.replace(' ! ', '! ')
  x = re.sub(r' \!$', '!', x)
  x = x.replace(' , ', ', ')
  x = x.replace(' : ', ': ')
  x = x.replace(' ; ', '; ')
  x = x.replace(' / ', '/')
  x = re.sub(r'\" ([^\"]+) \"', r'"\1"', x)
  x = re.sub(r'\' ([^\']+) \'', r"'\1'", x)
  x = re.sub(r'\( ([^\(\)]+) \)', r"(\1)", x)
  x = re.sub(r'\[ ([^\[\]]+) \]', r"[\1]", x)
  x = x.replace('$ ', '$')
  x = x.replace('£ ', '£')
  return x


def lambada_detokenizer(text):
  text = text.replace("“", '"')
  text = text.replace("”", '"')
  return '\n'+text.strip()


def scientific_papers_detokenizer(x):
  x = wt_detokenizer(x)
  x = lm1b_detokenizer(x)
  return x


class Text8Tokenizer(transformers.PreTrainedTokenizer):
  def __init__(
    self,
    bos_token='[BOS]',
    eos_token='[EOS]',
    sep_token='[SEP]',
    cls_token='[CLS]',
    pad_token='[PAD]',
    mask_token='[MASK]',
    unk_token='[UNK]',
    **kwargs):
    self.characters = list('abcdefghijklmnopqrstuvwxyz ')
    self._vocab_str_to_int = {
      '[CLS]': 0,
      '[SEP]': 1,
      '[BOS]': 2,
      '[EOS]': 3,
      '[MASK]': 4,
      '[PAD]': 5,
      '[RESERVED]': 6,
      '[UNK]': 7,
      ** {ch: i + 8 for i, ch in enumerate(self.characters)}}
    self._vocab_int_to_str = {
      v: k for k, v in self._vocab_str_to_int.items()}
    super().__init__(
      bos_token=bos_token,
      eos_token=eos_token,
      sep_token=sep_token,
      cls_token=cls_token,
      pad_token=pad_token,
      mask_token=mask_token,
      unk_token=unk_token,
      **kwargs)

  @property
  def vocab_size(self) -> int:
    return len(self._vocab_str_to_int)

  def _tokenize(self, text: str, **kwargs) -> typing.List[str]:
    return list(text.lower())

  def _convert_token_to_id(self, token: str) -> int:
    return self._vocab_str_to_int.get(
      token, self._vocab_str_to_int['[UNK]'])

  def _convert_id_to_token(self, index: int) -> str:
    return self._vocab_int_to_str[index]

  def convert_tokens_to_string(self, tokens):
    return ''.join(tokens)

  def get_vocab(self) -> typing.Dict[str, int]:
    return self._vocab_str_to_int


def get_lambada_test_dataset():
    url = "https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl"

    def read_jsonl_to_list(url):
      response = requests.get(url, stream=True)
      data_list = []

      # Process each line in the response content
      for line in response.iter_lines(decode_unicode=True):
        if line:
          data = json.loads(line)
          data_list.append(data)

      return data_list

    lambada_data = read_jsonl_to_list(url)
    dataset = datasets.Dataset.from_list(lambada_data)
    return dataset

def get_text8_dataset(cache_dir, max_seq_length=256,
                      drop_last=True, crop_train=False):
  """Adapted from:
    https://github.com/google-research/google-research/blob/master/d3pm/text/datasets.py#L344

    Args:
      cache_dir: str, path to cache directory.
      max_seq_length: int, maximum length of sequences.
          (default: 256, as in D3PM codebase.)
      drop_last: bool, whether to drop the last incomplete
          batch. (default: True, as in D3PM codebase.)
      crop_train: bool, whether to subsample contiguous
          subsequences from training example. serves to
          make sure transformer models with absolute position
          embeddings do not have incorrect position-wise
          marginals. (default: False, but necessary to match D3PM AR)

    Returns:
      dataset: dataset.DatasetDict, with keys 'train',
          'valid', 'test'.
  """
  url = 'http://mattmahoney.net/dc/text8.zip'
  if not crop_train:
    cache_dir = f'{cache_dir}/text8'
  else:
    cache_dir = f'{cache_dir}/text8-crop-train'
  split_names = ['train', 'validation', 'test']
  if not all([
    utils.fsspec_exists(os.path.join(cache_dir, split))
    for split in split_names
  ]):
    # Check if raw data exists
    raw_cache_dir = os.path.join(cache_dir, 'raw_data')
    if not all([
      utils.fsspec_exists(
        os.path.join(raw_cache_dir, f'text8.{split}.txt'))
      for split in split_names
    ]):
      if not utils.fsspec_exists(
        os.path.join(raw_cache_dir, 'text8.zip')):
        utils.fsspec_mkdirs(raw_cache_dir, exist_ok=True)
        LOGGER.info('Downloading text8 from URL {}.'.format(url))
        with (urllib.request.urlopen(url) as in_stream,
              open(os.path.join(raw_cache_dir, 'text8.zip'),
                   'wb') as out_file):
          shutil.copyfileobj(in_stream, out_file)

      with fsspec.open(
        os.path.join(raw_cache_dir, 'text8.zip'),
        'rb') as f:
        rawdata = zipfile.ZipFile(f).read(
          'text8').decode('utf-8')

      # Splits taken from D3PM codebase
      splits = {
        'train': rawdata[:90000000],
        'validation': rawdata[90000000: 95000000],
        'test': rawdata[95000000:],
      }

      for split, data in splits.items():
        _path = os.path.join(raw_cache_dir,
                             f'text8.{split}.txt')
        with fsspec.open(_path, 'w') as f:
          f.write(data)
    else:
      splits = {}
      for split in split_names:
        _path = os.path.join(raw_cache_dir,
                             f'text8.{split}.txt')
        with fsspec.open(_path, 'r') as f:
          splits[split] = f.read()

    # Chunk and save as datasets.DatasetDict
    def chunks(lst, n):
      """Yield successive n-sized chunks from lst."""
      for i in range(0, len(lst), n):
        yield lst[i:i + n]

    dataset_dict = {}
    for k, v in splits.items():
      if k == 'train' and crop_train == True:
        chunk_size = 2 * max_seq_length
      else:
        chunk_size = max_seq_length
      text = list(chunks(v, chunk_size))
      if drop_last and len(text[-1]) < chunk_size:
        text = text[:-1]
      dataset_dict[k] = datasets.Dataset.from_dict({'text': text})
    dataset = datasets.DatasetDict(dataset_dict)
    dataset.save_to_disk(cache_dir)
  else:
    dataset = datasets.load_from_disk(cache_dir)

  return dataset


def _group_texts(examples, block_size, bos, eos):
  # Concatenate all texts.
  concatenated_examples = list(itertools.chain(* examples['input_ids']))
  total_length = len(concatenated_examples)
  # TODO(yair): look into not dropping the remainder but rather padding it.
  # We drop the small remainder, and if the total_length < block_size - 2
  # we exclude this batch and return an empty dict.
  # We could add padding if the model supported it instead of
  # this drop, you can customize this part to your needs.
  new_block_size = block_size - 2  # [BOS] and [EOS] to be added
  total_length = (total_length // new_block_size) * new_block_size
  # Split by chunks of max_len.
  result = {}
  _values = []
  _attn_masks = []
  for i in range(0, total_length, new_block_size):
    _values.append(
      [bos]
      + concatenated_examples[i : i + new_block_size]
      + [eos])
    _attn_masks.append(torch.ones(block_size))
  result['input_ids'] = _values
  result['attention_mask'] = _attn_masks
  return result


def get_dataset(
    dataset_name, tokenizer, wrap, mode, cache_dir,
    block_size=1024, num_proc=16, streaming=False):  # 原来的num_proc=128 

  # 对 hf:// 这种「远程预处理数据」不要在这里做本地缓存检查
  if isinstance(dataset_name, str) and dataset_name.startswith('hf://'):
    pass
  else:
    if wrap:
      filename = f'{dataset_name}_{mode}_bs{block_size}_wrapped.dat'
    else:
      filename = f'{dataset_name}_{mode}_bs{block_size}_unwrapped.dat'
    _path = os.path.join(cache_dir, filename)
  
    if utils.fsspec_exists(_path):
      LOGGER.info(f'Loading data from: {_path}')
      return datasets.load_from_disk(_path).with_format('torch')
    LOGGER.info(f'Generating new data at: {_path}')


  crop_train = dataset_name == 'text8-crop'
  if mode == 'train' and crop_train:
    # double block size for sub-sampling
    block_size *= 2
  
  if dataset_name == 'wikitext103':
    dataset = datasets.load_dataset(
      'wikitext',
      name='wikitext-103-raw-v1',
      cache_dir=cache_dir)
  elif dataset_name == 'wikitext2':
    dataset = datasets.load_dataset(
      'wikitext',
      name='wikitext-2-raw-v1',
      cache_dir=cache_dir)
  elif dataset_name == 'ptb':
    dataset = datasets.load_dataset(
      'ptb_text_only', cache_dir=cache_dir)
  elif dataset_name == 'lambada':
    dataset = get_lambada_test_dataset()
  elif dataset_name == 'text8':
    assert wrap
    dataset = get_text8_dataset(
      cache_dir, max_seq_length=block_size)
  elif dataset_name == 'text8-crop':
    dataset = get_text8_dataset(
      cache_dir, max_seq_length=block_size, crop_train=True)
  elif dataset_name == 'openwebtext-train':
    dataset = datasets.load_dataset(
      'openwebtext',
      split='train[:-100000]',
      cache_dir=cache_dir,
      streaming=streaming)
  elif dataset_name == 'openwebtext-valid':
    dataset = datasets.load_dataset(
      'openwebtext',
      split='train[-100000:]',
      cache_dir=cache_dir,
      streaming=streaming)
  elif dataset_name == 'scientific_papers_arxiv':
    dataset = datasets.load_dataset(
      'scientific_papers', 'arxiv',
      trust_remote_code=True,
      cache_dir=cache_dir,
      streaming=streaming)
  elif dataset_name == 'scientific_papers_pubmed':
    dataset = datasets.load_dataset(
      'scientific_papers', 'pubmed',
      trust_remote_code=True,
      cache_dir=cache_dir,
      streaming=streaming)
  elif dataset_name == 'ag_news':
    dataset = datasets.load_dataset(
      'ag_news',
      cache_dir=cache_dir,
      streaming=streaming)
  # === 自定义数据集 ===
  elif dataset_name == 'swallow-code':
    dataset = datasets.load_dataset(
      'tokyotech-llm/swallow-code',
      name='swallow-code',
      cache_dir=cache_dir,
      streaming=streaming,
      trust_remote_code=True)
  elif dataset_name == 'swallow-math':
    dataset = datasets.load_dataset(
      'tokyotech-llm/swallow-math',
      name='default',
      cache_dir=cache_dir,
      streaming=streaming,
      trust_remote_code=True)
  elif dataset_name == 'fineweb-edu':
    dataset = datasets.load_dataset(
      'HuggingFaceFW/fineweb-edu',
      name='default',
      cache_dir=cache_dir,
      streaming=streaming,
      trust_remote_code=True)
  elif dataset_name == 'skypile':
    dataset = datasets.load_dataset(
      'Skywork/SkyPile-150B',
      cache_dir=cache_dir,
      streaming=streaming,
      trust_remote_code=True)
  elif dataset_name == 'mixed-custom':
    # ================= 按字节比例采样混合数据集 =================
    # 总目标大小（根据 mode 区分）
    if mode == 'train':
        TOTAL_SIZE_GB = 5  # 训练集：全量数据
    else:
        TOTAL_SIZE_GB = 0.5  # 验证集：0.5GB 足够评估 loss

    # 数据集配比（按字节）
    RATIOS = {
        'code': 0.70,      # 70%
        'math': 0.10,      # 10%
        'fineweb': 0.15,   # 15%
        'skypile': 0.05,   # 5%
    }

    # 计算各数据集目标字节数
    target_bytes = {k: int(v * TOTAL_SIZE_GB * 1024**3) for k, v in RATIOS.items()}

    LOGGER.info(f"=== 按字节采样混合数据集 ===")
    LOGGER.info(f"总目标大小: {TOTAL_SIZE_GB} GB")
    for k, v in target_bytes.items():
        LOGGER.info(f"  {k}: {v / 1024**3:.2f} GB ({RATIOS[k]*100:.0f}%)")

    # 1. swallow-code 采样 (70%)
    LOGGER.info(f"\n[1/4] 加载 swallow-code...")
    ds_code_raw = datasets.load_dataset(
      'tokyotech-llm/swallow-code',
      name='swallow-code',  # 必须指定 config name
      cache_dir=cache_dir,
      streaming=True,  # 强制流式以支持大数据集
      trust_remote_code=True)
    # 处理 DatasetDict 和 IterableDatasetDict
    if hasattr(ds_code_raw, 'keys'):
      ds_code_raw = ds_code_raw['train']
    ds_code_raw = ds_code_raw.shuffle(buffer_size=100000, seed=42)
    ds_code = create_byte_sampled_dataset(ds_code_raw, target_bytes['code'], dataset_name='swallow-code')

    # 2. swallow-math 采样 (10%)
    LOGGER.info(f"\n[2/4] 加载 swallow-math...")
    ds_math_raw = datasets.load_dataset(
      'tokyotech-llm/swallow-math',
      name='default',
      cache_dir=cache_dir,
      streaming=True,
      trust_remote_code=True)
    if hasattr(ds_math_raw, 'keys'):
      ds_math_raw = ds_math_raw['train']
    ds_math_raw = ds_math_raw.shuffle(buffer_size=100000, seed=42)
    ds_math = create_byte_sampled_dataset(ds_math_raw, target_bytes['math'], dataset_name='swallow-math')

    # 3. fineweb-edu 采样 (15%)
    LOGGER.info(f"\n[3/4] 加载 fineweb-edu...")
    ds_fineweb_raw = datasets.load_dataset(
      'HuggingFaceFW/fineweb-edu',
      name='sample-10BT',  # 使用采样版本，更快
      cache_dir=cache_dir,
      streaming=True,
      trust_remote_code=True)
    if hasattr(ds_fineweb_raw, 'keys'):
      ds_fineweb_raw = ds_fineweb_raw['train']
    ds_fineweb_raw = ds_fineweb_raw.shuffle(buffer_size=100000, seed=42)
    ds_fineweb = create_byte_sampled_dataset(ds_fineweb_raw, target_bytes['fineweb'], dataset_name='fineweb-edu')

    # 4. skypile 采样 (5%)
    LOGGER.info(f"\n[4/4] 加载 skypile...")
    ds_skypile_raw = datasets.load_dataset(
      'Skywork/SkyPile-150B',
      cache_dir=cache_dir,
      streaming=True,
      trust_remote_code=True)
    if hasattr(ds_skypile_raw, 'keys'):
      ds_skypile_raw = ds_skypile_raw['train']
    ds_skypile_raw = ds_skypile_raw.shuffle(buffer_size=100000, seed=42)
    ds_skypile = create_byte_sampled_dataset(ds_skypile_raw, target_bytes['skypile'], dataset_name='skypile')

    # 合并所有数据集
    LOGGER.info(f"\n合并数据集...")
    dataset = datasets.concatenate_datasets([ds_code, ds_math, ds_fineweb, ds_skypile])

    # 最终 shuffle 确保混合均匀
    dataset = dataset.shuffle(seed=42)

    LOGGER.info(f"混合数据集完成: 共 {len(dataset)} 条")

    # 打印前后三条原始文本样本
    print_dataset_samples(dataset, num_samples=3, name="Mixed-Custom 原始文本")

    # ===== 使用分批处理避免内存溢出 =====
    LOGGER.info("\n===== 开始分批处理（避免内存溢出）=====")
    chunked_dataset = process_mixed_custom_in_batches(
        dataset=dataset,
        tokenizer=tokenizer,
        block_size=block_size,
        cache_dir=cache_dir,
        num_proc=num_proc,
        batch_size=200000  # 每批 20万条
    )

    # 保存最终结果
    chunked_dataset.save_to_disk(_path)
    chunked_dataset = chunked_dataset.with_format('torch')

    # 打印最终处理后的样本
    print_dataset_samples(chunked_dataset, tokenizer=tokenizer, num_samples=3,
                         name="Mixed-Custom 最终数据 (tokenized + grouped)")

    return chunked_dataset
    # ===== 分批处理结束 =====

  elif dataset_name == 'mixed-custom-preprocessed':
    # ================= 加载预处理好的分片数据（本地）=================
    # 预处理数据由 preprocess_distributed.py 生成
    # 数据路径格式: {cache_dir}/shards/shard_0000, shard_0001, ...
    # 或者合并后的: {cache_dir}/merged_dataset

    shards_dir = os.path.join(cache_dir, 'shards')
    merged_path = os.path.join(cache_dir, 'merged_dataset')

    # 优先加载合并后的数据集
    if utils.fsspec_exists(merged_path):
      LOGGER.info(f"加载合并后的预处理数据: {merged_path}")
      chunked_dataset = datasets.load_from_disk(merged_path)
    elif utils.fsspec_exists(shards_dir):
      # 加载所有分片并合并
      import glob
      shard_paths = sorted(glob.glob(os.path.join(shards_dir, 'shard_*')))
      if not shard_paths:
        raise ValueError(f"未找到预处理分片数据: {shards_dir}")

      LOGGER.info(f"发现 {len(shard_paths)} 个预处理分片，正在合并...")
      all_shards = []
      for shard_path in shard_paths:
        LOGGER.info(f"  加载: {shard_path}")
        shard = datasets.load_from_disk(shard_path)
        all_shards.append(shard)

      chunked_dataset = datasets.concatenate_datasets(all_shards)
      LOGGER.info(f"合并完成: 共 {len(chunked_dataset):,} 条序列")

      # 保存合并后的数据集，下次可以直接加载
      LOGGER.info(f"保存合并数据到: {merged_path}")
      chunked_dataset.save_to_disk(merged_path)
    else:
      raise ValueError(
        f"未找到预处理数据！请先运行 preprocess_distributed.py 进行数据预处理。\n"
        f"期望路径: {shards_dir} 或 {merged_path}"
      )

    # 根据 mode 分割训练集和验证集
    if mode == 'train':
      # 取前 95% 作为训练集
      train_size = int(len(chunked_dataset) * 0.95)
      chunked_dataset = chunked_dataset.select(range(train_size))
      LOGGER.info(f"训练集大小: {len(chunked_dataset):,} 条序列")
    else:
      # 取后 5% 作为验证集
      train_size = int(len(chunked_dataset) * 0.95)
      chunked_dataset = chunked_dataset.select(range(train_size, len(chunked_dataset)))
      LOGGER.info(f"验证集大小: {len(chunked_dataset):,} 条序列")

    chunked_dataset = chunked_dataset.with_format('torch')
    return chunked_dataset

  elif dataset_name.startswith('hf://'):
    # ================= 从 HuggingFace Hub 加载预处理数据 =================
    # 格式: hf://username/dataset-name
    # 例如: hf://myname/diffusion-llm-200gb

    repo_id = dataset_name[5:]  # 去掉 "hf://" 前缀
    LOGGER.info(f"从 HuggingFace Hub 加载预处理数据: {repo_id}")

    # 本地缓存路径
    local_cache = os.path.join(cache_dir, f"hf_cache_{repo_id.replace('/', '_')}")
    merged_path = os.path.join(local_cache, 'merged_dataset')

    # 检查本地缓存
    if utils.fsspec_exists(merged_path):
      LOGGER.info(f"从本地缓存加载: {merged_path}")
      chunked_dataset = datasets.load_from_disk(merged_path)
    else:
      # 从 HuggingFace 下载
      from huggingface_hub import snapshot_download, list_repo_files

      LOGGER.info(f"下载数据集...")
      os.makedirs(local_cache, exist_ok=True)

      # 检查是否有分片结构
      try:
        files = list_repo_files(repo_id, repo_type="dataset")
        has_shards = any('shards/' in f for f in files)
      except Exception as e:
        LOGGER.error(f"无法访问仓库 {repo_id}: {e}")
        raise

      if has_shards:
        # 下载分片数据
        LOGGER.info("检测到分片结构，下载分片...")
        download_dir = snapshot_download(
          repo_id=repo_id,
          repo_type="dataset",
          local_dir=os.path.join(local_cache, "download"),
          allow_patterns=["shards/*"],
        )

        # 合并分片
        import glob
        shard_paths = sorted(glob.glob(os.path.join(download_dir, "shards", "shard_*")))
        LOGGER.info(f"找到 {len(shard_paths)} 个分片，正在合并...")

        all_shards = []
        for shard_path in shard_paths:
          LOGGER.info(f"  加载: {os.path.basename(shard_path)}")
          shard = datasets.load_from_disk(shard_path)
          all_shards.append(shard)

        chunked_dataset = datasets.concatenate_datasets(all_shards)
        chunked_dataset = chunked_dataset.shuffle(seed=42)
        LOGGER.info(f"合并完成: 共 {len(chunked_dataset):,} 条序列")

        # 保存到本地缓存
        LOGGER.info(f"保存到本地缓存: {merged_path}")
        chunked_dataset.save_to_disk(merged_path)
      else:
        # 直接加载数据集 (已经是合并后的格式)
        LOGGER.info("加载完整数据集...")
        chunked_dataset = datasets.load_dataset(repo_id, cache_dir=local_cache)
        if isinstance(chunked_dataset, datasets.DatasetDict):
          # 如果有 train/test split，合并它们或只取 train
          if 'train' in chunked_dataset:
            chunked_dataset = chunked_dataset['train']
          else:
            chunked_dataset = datasets.concatenate_datasets(list(chunked_dataset.values()))

        # 保存到本地缓存
        LOGGER.info(f"保存到本地缓存: {merged_path}")
        chunked_dataset.save_to_disk(merged_path)

    # 根据 mode 分割训练集和验证集
    if mode == 'train':
      train_size = int(len(chunked_dataset) * 0.95)
      chunked_dataset = chunked_dataset.select(range(train_size))
      LOGGER.info(f"训练集大小: {len(chunked_dataset):,} 条序列")
    else:
      train_size = int(len(chunked_dataset) * 0.95)
      chunked_dataset = chunked_dataset.select(range(train_size, len(chunked_dataset)))
      LOGGER.info(f"验证集大小: {len(chunked_dataset):,} 条序列")

    chunked_dataset = chunked_dataset.with_format('torch')
    return chunked_dataset

  else:
    dataset = datasets.load_dataset(
      dataset_name,
      cache_dir=cache_dir,
      streaming=streaming)

  if dataset_name in ['lambada', 'openwebtext-train',
                      'openwebtext-valid', 'mixed-custom']:
    data = dataset
  elif dataset_name in ['swallow-code', 'swallow-math', 'fineweb-edu', 'skypile']:
    # 这些数据集流式加载时直接返回 IterableDataset
    if streaming or not isinstance(dataset, datasets.DatasetDict):
      data = dataset
    else:
      data = dataset['train'] if mode == 'train' else dataset.get(mode, dataset['train'])
  else:
    data = dataset[mode]

  if dataset_name.startswith('wikitext'):
    detokenizer = wt_detokenizer
  elif dataset_name == 'ptb':
    detokenizer = ptb_detokenizer
  elif dataset_name == 'lm1b':
    detokenizer = lm1b_detokenizer
  elif dataset_name == 'lambada':
    detokenizer = lambada_detokenizer
  elif dataset_name.startswith('scientific_papers'):
    detokenizer = scientific_papers_detokenizer
  else:
    detokenizer = None

  def _apply_detokenizer(detokenizer):
    def detok(text):
      for i, t in enumerate(text, 0):
        text[i] = detokenizer(t)
      return text
    return detok
  
  EOS = tokenizer.encode(tokenizer.eos_token)[0]
  BOS = tokenizer.encode(tokenizer.bos_token)[0]

  def preprocess_and_tokenize(example):
    if dataset_name == 'ptb':
      text = example['sentence']
    elif 'scientific_papers' in dataset_name:
      text = example['article']
    elif dataset_name in ['swallow-code', 'swallow-math']:
      # tokyotech-llm 数据集使用 'text' 字段
      text = example['text']
    elif dataset_name == 'fineweb-edu':
      # fineweb-edu 使用 'text' 字段
      text = example['text']
    elif dataset_name == 'skypile':
      # SkyPile-150B 使用 'text' 字段
      text = example['text']
    elif dataset_name == 'mixed-custom':
      # 混合数据集统一用 'text' 字段
      text = example['text']
    else:
      text = example['text']
    
    if detokenizer is not None:
      text = _apply_detokenizer(detokenizer)(text)

    tokenizer.padding_side = 'right'
    tokenizer.truncation_side = 'right'

    if wrap:
      tokens = tokenizer(text,
                         add_special_tokens=False,
                         return_attention_mask=False,
                         return_token_type_ids=False)
      tokens = {'input_ids':
                [t + [EOS] for t in tokens['input_ids']]}
      # Still missing BOS, but will be added in group_texts
    else:
      tokens = tokenizer(text,
                         max_length=block_size,
                         padding='max_length',
                         truncation=True,
                         add_special_tokens=True,
                         return_attention_mask=True,
                         return_token_type_ids=True)
    return tokens

  if streaming:
    tokenized_dataset = data.map(
      preprocess_and_tokenize,
      batched=True,
      desc='Tokenizing')
  else:
    tokenized_dataset = data.map(
      preprocess_and_tokenize,
      batched=True,
      num_proc=num_proc,
      load_from_cache_file=True,
      desc='Tokenizing')
  if dataset_name == 'ptb':
    tokenized_dataset = tokenized_dataset.remove_columns(
      'sentence')
  elif 'scientific_papers' in dataset_name:
    tokenized_dataset = tokenized_dataset.remove_columns([
      'article', 'abstract', 'section_names'])
  elif dataset_name == 'ag_news':
    tokenized_dataset = tokenized_dataset.remove_columns(
      ['text', 'label'])
  else:
    tokenized_dataset = tokenized_dataset.remove_columns(
      'text')

  if not wrap:
    tokenized_dataset.save_to_disk(_path)
    result = tokenized_dataset.with_format('torch')
    # 打印 tokenize 后的样本
    if not streaming and dataset_name == 'mixed-custom':
      print_dataset_samples(result, tokenizer=tokenizer, num_samples=3,
                           name="Mixed-Custom Tokenized (unwrapped)")
    return result

  group_texts = functools.partial(
    _group_texts, block_size=block_size, bos=BOS, eos=EOS)
  if streaming:
    chunked_dataset = tokenized_dataset.map(
      group_texts,
      batched=True,
      desc='Grouping')
  else:
    chunked_dataset = tokenized_dataset.map(
      group_texts,
      batched=True,
      num_proc=num_proc,
      load_from_cache_file=True,
      desc='Grouping')
    chunked_dataset.save_to_disk(_path)
  chunked_dataset = chunked_dataset.with_format('torch')

  # 打印最终处理后的样本
  if not streaming and dataset_name == 'mixed-custom':
    print_dataset_samples(chunked_dataset, tokenizer=tokenizer, num_samples=3,
                         name="Mixed-Custom 最终数据 (tokenized + grouped)")

  return chunked_dataset


def get_tokenizer(config):
  if config.data.tokenizer_name_or_path == 'text8':
    tokenizer = Text8Tokenizer()
  elif config.data.tokenizer_name_or_path == 'bert-base-uncased':
    tokenizer = transformers.BertTokenizer.\
      from_pretrained('bert-base-uncased')
  elif config.data.tokenizer_name_or_path == 'custom':
    from transformers import GPT2TokenizerFast
    custom_tokenizer_path = '/home/ubuntu/qw/workspace/diffusionLLM/SEDDcoder_tokenizer'
    tokenizer = GPT2TokenizerFast(
      vocab_file=f'{custom_tokenizer_path}/vocab.json',
      merges_file=f'{custom_tokenizer_path}/merges.txt',
      bos_token="<|endoftext|>",
      eos_token="<|endoftext|>",
      unk_token="<|endoftext|>",
      pad_token="<pad>",
      mask_token="<mask>",
      add_prefix_space=False,
      additional_special_tokens=["<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>"],
    )
    print(f"[Custom Tokenizer] vocab_size: {tokenizer.vocab_size}")
  else:
    tokenizer = transformers.AutoTokenizer.from_pretrained(
      config.data.tokenizer_name_or_path)

  if (isinstance(tokenizer, transformers.GPT2TokenizerFast)
      or isinstance(tokenizer, transformers.GPT2Tokenizer)):
    tokenizer._tokenizer.post_processor = tokenizers.processors.BertProcessing(
      (tokenizer.bos_token, tokenizer.bos_token_id),
      (tokenizer.eos_token, tokenizer.eos_token_id))

  # For wrapped batches:
  #  [BOS] sent1 [EOS] sent2-fragment [EOS]
  #  [BOS] sent2-fragment [EOS] sent3 [EOS]
  if tokenizer.bos_token is None:
    if tokenizer.cls_token is None:
      raise AttributeError(
        'Tokenizer must have a bos_token or '
        f'cls_token: {tokenizer}')
    tokenizer.bos_token = tokenizer.cls_token
  if tokenizer.eos_token is None:
    if tokenizer.sep_token is None:
      raise AttributeError(
        'Tokenizer must have a eos_token '
        f'or sep_token: {tokenizer}')
    tokenizer.eos_token = tokenizer.sep_token
  if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})

  return tokenizer
    

def get_dataloaders(config, tokenizer, skip_train=False,
                    skip_valid=False, valid_seed=None):
  num_gpus = torch.cuda.device_count()
  assert (config.loader.global_batch_size
          == (config.loader.batch_size
              * config.trainer.num_nodes
              * num_gpus
              * config.trainer.accumulate_grad_batches))
  if config.loader.global_batch_size % (
    num_gpus * config.trainer.accumulate_grad_batches) != 0:
    raise ValueError(
      f'Train Batch Size {config.training.batch_size}'
      f'not divisible by {num_gpus} gpus with accumulation '
      f'{config.trainer.accumulate_grad_batches}.')
  if config.loader.eval_global_batch_size % num_gpus != 0:
    raise ValueError(
      f'Eval Batch Size for {config.eval.batch_size} '
      f'not divisible by {num_gpus}.')
  if skip_train:
    train_set = None
  else:
    train_set = get_dataset(
      config.data.train,
      tokenizer,
      mode='train',
      wrap=config.data.wrap,
      cache_dir=config.data.cache_dir,
      block_size=config.model.length)
  
  if config.data.valid in ['text8', 'lm1b', 'ag_news']:
    validation_split = 'test'
  else:
    validation_split = 'validation'
  if skip_valid:
    valid_set = None
  else:
    valid_set = get_dataset(
      config.data.valid,
      tokenizer,
      wrap=config.data.wrap,
      mode=validation_split,
      cache_dir=config.data.cache_dir,
      block_size=config.model.length,
      streaming=False)

  if skip_train:
    train_loader = None
  else:
    train_loader = torch.utils.data.DataLoader(
      train_set,
      batch_size=config.loader.batch_size,
      num_workers=config.loader.num_workers,
      pin_memory=config.loader.pin_memory,
      shuffle=not config.data.streaming,
      persistent_workers=True)
    train_loader.tokenizer = tokenizer
  if skip_valid:
    valid_loader = None
  else:
    if valid_seed is None:
      shuffle_valid = False
      generator = None
    else:
      shuffle_valid = True
      generator = torch.Generator().manual_seed(valid_seed)
    valid_loader = torch.utils.data.DataLoader(
      valid_set,
      batch_size=config.loader.eval_batch_size,
      num_workers=config.loader.num_workers,
      pin_memory=config.loader.pin_memory,
      shuffle=shuffle_valid,
      generator=generator)
    # Will be used in generative perplexity calculation
    valid_loader.tokenizer = tokenizer

  return train_loader, valid_loader


# Samplers adapted from: https://github.com/Dao-AILab/flash-attention/blob/main/training/src/datamodules/fault_tolerant_sampler.py


class RandomFaultTolerantSampler(torch.utils.data.RandomSampler):

  def __init__(self, *args, generator=None, **kwargs):
    # TD [2022-07-17]: We don't force the seed to be zero. We generate random seed,
    # which should be reproducible if pl.seed_everything was called beforehand.
    # This means that changing the seed of the experiment will also change the
    # sampling order.
    if generator is None:
      seed = int(torch.empty((), dtype=torch.int64).random_().item())
      generator = torch.Generator().manual_seed(seed)
    kwargs.pop('shuffle', None)
    super().__init__(*args, generator=generator, **kwargs)
    self.counter = 0
    self.restarting = False

  def state_dict(self):
    return {'random_state': self.generator.get_state(),
            'counter': self.counter}

  def load_state_dict(self, state_dict):
    self.generator.set_state(state_dict.get('random_state'))
    self.counter = state_dict['counter']
    # self.start_counter = self.counter
    self.restarting = True

  # TD [2022-08-28] Setting the len will cause PL to think there are only a few batches left per
  # epoch, and subsequent epoch will have very few batches.

  def __iter__(self) -> typing.Iterator[int]:
    n = len(self.data_source)

    self.state = self.generator.get_state()
    indices = torch.randperm(n, generator=self.generator).tolist()

    if not self.restarting:
      self.counter = 0
    else:
      indices = indices[self.counter:]
      self.restarting = False

    for index in indices:
      self.counter += 1
      yield index

    self.counter = 0


class FaultTolerantDistributedSampler(torch.utils.data.DistributedSampler):

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.counter = 0
    self.restarting = False

  def state_dict(self):
    return {'epoch': self.epoch, 'counter': self.counter}

  def load_state_dict(self, state_dict):
    self.epoch = state_dict['epoch']
    self.counter = state_dict['counter']
    self.restarting = True

  # TD [2022-08-28] Setting the len will cause PL to think there are only a few batches left per
  # epoch, and subsequent epoch will have very few batches.
  def __iter__(self):
    if self.shuffle:
      # deterministically shuffle based on epoch and seed
      g = torch.Generator()
      g.manual_seed(self.seed + self.epoch)
      indices = torch.randperm(len(self.dataset), generator=g).tolist()  # type: ignore[arg-type]
    else:
      indices = list(range(len(self.dataset)))  # type: ignore[arg-type]

    if not self.drop_last:
      # add extra samples to make it evenly divisible
      padding_size = self.total_size - len(indices)
      if padding_size <= len(indices):
        indices += indices[:padding_size]
      else:
        indices += (indices * math.ceil(
          padding_size / len(indices)))[:padding_size]
    else:
      # remove tail of data to make it evenly divisible.
      indices = indices[:self.total_size]
    assert len(indices) == self.total_size

    # subsample
    indices = indices[self.rank:self.total_size:self.num_replicas]
    assert len(indices) == self.num_samples

    if not self.restarting:
      self.counter = 0
    else:
      indices = indices[self.counter:]
      self.restarting = False

    for index in indices:
      self.counter += 1
      yield index

    self.counter = 0