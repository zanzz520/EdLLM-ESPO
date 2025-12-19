#!/usr/bin/env python
"""
上传处理好的数据到 HuggingFace Hub

支持两种模式:
1. 上传单个分片 (每台机器处理完后直接上传)
2. 上传合并后的完整数据集

使用方法:
    # 上传单个分片
    python upload_to_hf.py --shard_path /data/shards/shard_0000 --repo_id your-username/dataset-name --shard_mode

    # 上传合并后的数据集
    python upload_to_hf.py --dataset_path /data/mixed_custom_200gb --repo_id your-username/dataset-name

    # 合并远程分片 (从 HuggingFace 下载所有分片并合并)
    python upload_to_hf.py --merge_remote --repo_id your-username/dataset-name --output_path /data/merged
"""

import argparse
import glob
import json
import os
import sys

import datasets
from huggingface_hub import HfApi, login, create_repo, upload_folder, list_repo_files

import utils

LOGGER = utils.get_logger(__name__)


def upload_shard(shard_path: str, repo_id: str, shard_id: int = None, private: bool = True):
    """
    上传单个分片到 HuggingFace Hub

    Args:
        shard_path: 分片本地路径
        repo_id: HuggingFace repo ID (格式: username/dataset-name)
        shard_id: 分片 ID (如果为 None，从路径中提取)
        private: 是否设为私有仓库
    """

    # 从路径提取 shard_id
    if shard_id is None:
        basename = os.path.basename(shard_path)
        if basename.startswith('shard_'):
            shard_id = int(basename.split('_')[1])
        else:
            shard_id = 0

    LOGGER.info("=" * 60)
    LOGGER.info(f"上传分片到 HuggingFace Hub")
    LOGGER.info("=" * 60)
    LOGGER.info(f"分片路径: {shard_path}")
    LOGGER.info(f"Repo ID: {repo_id}")
    LOGGER.info(f"Shard ID: {shard_id}")

    api = HfApi()

    # 创建仓库 (如果不存在)
    try:
        create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
        LOGGER.info(f"仓库已创建/存在: {repo_id}")
    except Exception as e:
        LOGGER.error(f"创建仓库失败: {e}")
        raise

    # 上传分片到子目录
    path_in_repo = f"shards/shard_{shard_id:04d}"

    LOGGER.info(f"上传到: {path_in_repo}")

    try:
        upload_folder(
            folder_path=shard_path,
            repo_id=repo_id,
            repo_type="dataset",
            path_in_repo=path_in_repo,
            commit_message=f"Upload shard {shard_id}",
        )
        LOGGER.info(f"分片 {shard_id} 上传成功!")
    except Exception as e:
        LOGGER.error(f"上传失败: {e}")
        raise

    # 更新分片索引文件
    update_shard_index(repo_id, shard_id, shard_path)

    return True


def update_shard_index(repo_id: str, shard_id: int, shard_path: str):
    """更新分片索引文件"""

    api = HfApi()
    index_path = "shard_index.json"

    # 尝试下载现有索引
    try:
        from huggingface_hub import hf_hub_download
        local_index = hf_hub_download(repo_id=repo_id, filename=index_path, repo_type="dataset")
        with open(local_index, 'r') as f:
            index = json.load(f)
    except:
        index = {"shards": {}, "total_shards": None}

    # 读取分片元信息
    meta_path = os.path.join(shard_path, 'shard_meta.json')
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            meta = json.load(f)
        index["shards"][str(shard_id)] = meta
        if meta.get("total_shards"):
            index["total_shards"] = meta["total_shards"]

    # 上传更新后的索引
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(index, f, indent=2)
        temp_path = f.name

    try:
        api.upload_file(
            path_or_fileobj=temp_path,
            path_in_repo=index_path,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Update shard index (added shard {shard_id})",
        )
        LOGGER.info(f"分片索引已更新")
    finally:
        os.unlink(temp_path)


def upload_merged_dataset(dataset_path: str, repo_id: str, private: bool = True):
    """
    上传合并后的完整数据集

    Args:
        dataset_path: 数据集本地路径
        repo_id: HuggingFace repo ID
        private: 是否设为私有仓库
    """

    LOGGER.info("=" * 60)
    LOGGER.info(f"上传数据集到 HuggingFace Hub")
    LOGGER.info("=" * 60)
    LOGGER.info(f"数据集路径: {dataset_path}")
    LOGGER.info(f"Repo ID: {repo_id}")

    # 加载数据集
    LOGGER.info("加载数据集...")
    dataset = datasets.load_from_disk(dataset_path)
    LOGGER.info(f"数据集大小: {len(dataset):,} 条")

    # 推送到 Hub
    LOGGER.info("上传中 (这可能需要较长时间)...")
    dataset.push_to_hub(
        repo_id,
        private=private,
        commit_message="Upload complete dataset",
    )

    LOGGER.info("=" * 60)
    LOGGER.info("上传完成!")
    LOGGER.info(f"数据集地址: https://huggingface.co/datasets/{repo_id}")
    LOGGER.info("=" * 60)


def merge_remote_shards(repo_id: str, output_path: str, cleanup_local: bool = False):
    """
    从 HuggingFace 下载所有分片并合并

    Args:
        repo_id: HuggingFace repo ID
        output_path: 本地输出路径
        cleanup_local: 合并后是否删除本地分片
    """
    from huggingface_hub import snapshot_download

    LOGGER.info("=" * 60)
    LOGGER.info(f"从 HuggingFace 下载并合并分片")
    LOGGER.info("=" * 60)
    LOGGER.info(f"Repo ID: {repo_id}")

    # 下载整个仓库
    LOGGER.info("下载分片...")
    local_dir = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=os.path.join(output_path, "download_temp"),
    )

    # 查找分片
    shard_dirs = sorted(glob.glob(os.path.join(local_dir, "shards", "shard_*")))
    LOGGER.info(f"找到 {len(shard_dirs)} 个分片")

    if not shard_dirs:
        LOGGER.error("未找到任何分片")
        return None

    # 合并
    LOGGER.info("合并分片...")
    all_shards = []
    for shard_dir in shard_dirs:
        LOGGER.info(f"加载: {shard_dir}")
        shard = datasets.load_from_disk(shard_dir)
        all_shards.append(shard)

    merged = datasets.concatenate_datasets(all_shards)
    merged = merged.shuffle(seed=42)

    # 保存
    final_path = os.path.join(output_path, "merged")
    LOGGER.info(f"保存到: {final_path}")
    merged.save_to_disk(final_path)

    # 清理
    if cleanup_local:
        import shutil
        shutil.rmtree(os.path.join(output_path, "download_temp"))

    LOGGER.info("=" * 60)
    LOGGER.info("合并完成!")
    LOGGER.info(f"总序列数: {len(merged):,}")
    LOGGER.info(f"输出路径: {final_path}")
    LOGGER.info("=" * 60)

    return merged


def check_upload_status(repo_id: str):
    """检查上传状态"""

    LOGGER.info("=" * 60)
    LOGGER.info(f"检查上传状态: {repo_id}")
    LOGGER.info("=" * 60)

    try:
        from huggingface_hub import hf_hub_download
        local_index = hf_hub_download(repo_id=repo_id, filename="shard_index.json", repo_type="dataset")
        with open(local_index, 'r') as f:
            index = json.load(f)

        total = index.get("total_shards", "未知")
        uploaded = len(index.get("shards", {}))

        LOGGER.info(f"总分片数: {total}")
        LOGGER.info(f"已上传: {uploaded}")

        if index.get("shards"):
            LOGGER.info("\n已上传的分片:")
            total_seqs = 0
            for shard_id, meta in sorted(index["shards"].items(), key=lambda x: int(x[0])):
                num_seqs = meta.get("num_sequences", 0)
                total_seqs += num_seqs
                LOGGER.info(f"  Shard {shard_id}: {num_seqs:,} 条序列")
            LOGGER.info(f"\n总序列数: {total_seqs:,}")

        if total != "未知" and uploaded < total:
            missing = set(range(total)) - set(int(s) for s in index["shards"].keys())
            LOGGER.info(f"\n缺少的分片: {sorted(missing)}")
        elif total != "未知" and uploaded == total:
            LOGGER.info("\n所有分片已上传完成!")

    except Exception as e:
        LOGGER.error(f"检查失败: {e}")
        LOGGER.info("仓库可能不存在或没有分片索引")


def main():
    parser = argparse.ArgumentParser(description='上传数据到 HuggingFace Hub')

    # 通用参数
    parser.add_argument('--repo_id', type=str, required=True,
                        help='HuggingFace repo ID (格式: username/dataset-name)')
    parser.add_argument('--private', action='store_true', default=True,
                        help='设为私有仓库 (默认: True)')
    parser.add_argument('--public', action='store_true',
                        help='设为公开仓库')
    parser.add_argument('--token', type=str,
                        help='HuggingFace token (也可以用 HF_TOKEN 环境变量)')

    # 上传分片
    parser.add_argument('--shard_path', type=str,
                        help='分片路径 (上传单个分片)')
    parser.add_argument('--shard_id', type=int,
                        help='分片 ID (可选，默认从路径提取)')

    # 上传完整数据集
    parser.add_argument('--dataset_path', type=str,
                        help='数据集路径 (上传合并后的数据集)')

    # 远程合并
    parser.add_argument('--merge_remote', action='store_true',
                        help='从 HuggingFace 下载并合并所有分片')
    parser.add_argument('--output_path', type=str,
                        help='合并输出路径')

    # 检查状态
    parser.add_argument('--status', action='store_true',
                        help='检查上传状态')

    args = parser.parse_args()

    # 处理 private/public
    private = not args.public

    # 登录
    if args.token:
        login(token=args.token)
    elif os.environ.get('HF_TOKEN'):
        login(token=os.environ['HF_TOKEN'])
    else:
        LOGGER.info("提示: 使用 --token 或设置 HF_TOKEN 环境变量")
        LOGGER.info("或者先运行: huggingface-cli login")

    # 执行操作
    if args.status:
        check_upload_status(args.repo_id)
    elif args.shard_path:
        upload_shard(args.shard_path, args.repo_id, args.shard_id, private)
    elif args.dataset_path:
        upload_merged_dataset(args.dataset_path, args.repo_id, private)
    elif args.merge_remote:
        if not args.output_path:
            print("错误: --merge_remote 需要指定 --output_path")
            sys.exit(1)
        merge_remote_shards(args.repo_id, args.output_path)
    else:
        parser.print_help()
        print("\n示例:")
        print("  # 上传单个分片")
        print("  python upload_to_hf.py --shard_path /data/shards/shard_0000 --repo_id your-name/dataset")
        print("")
        print("  # 检查上传状态")
        print("  python upload_to_hf.py --status --repo_id your-name/dataset")
        print("")
        print("  # 上传完整数据集")
        print("  python upload_to_hf.py --dataset_path /data/merged --repo_id your-name/dataset")


if __name__ == '__main__':
    main()
