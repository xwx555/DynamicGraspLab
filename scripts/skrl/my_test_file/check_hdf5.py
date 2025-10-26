import h5py


def print_hdf5_structure(file_path):
    """
    递归打印HDF5文件结构
    """

    def print_group(name, obj, indent_level=0):
        """递归打印组和数据集信息"""
        indent = "  " * indent_level

        if isinstance(obj, h5py.Group):
            # 打印组信息
            print(f"{indent} Group: {name}")
            # 递归处理子项
            for key in obj.keys():
                sub_item = obj[key]
                print_group(f"{name}/{key}", sub_item, indent_level + 1)

        elif isinstance(obj, h5py.Dataset):
            # 打印数据集信息
            dtype = obj.dtype
            shape = obj.shape
            compression = obj.compression if obj.compression else "None"
            print(f"{indent}  Dataset: {name}")
            print(f"{indent}  ├─ Shape: {shape}")
            print(f"{indent}  ├─ Dtype: {dtype}")
            print(f"{indent}  └─ Compression: {compression}")

    try:
        with h5py.File(file_path, "r") as f:
            print("\n" + "=" * 50)
            print(f"HDF5 Structure: {file_path}")
            print("=" * 50)
            print_group("/", f)  # 从根组开始

    except Exception as e:
        print(f"Error reading file: {e}")


if __name__ == "__main__":
    # 替换为你的HDF5文件路径
    file_path = "/home/xwx/文档/CL/GraspTest/ProposedCL_seed0_20250618_102251.hdf5"
    print_hdf5_structure(file_path)
