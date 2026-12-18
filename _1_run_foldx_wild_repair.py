import os
import subprocess
import time

# 设置 FoldX 路径
FOLDX_PATH = "C:/Users/LENOVO/Desktop/Foldx/foldx.exe"  # Windows

# 输入 & 输出文件夹
INPUT_FOLDER = "1192_KUN-GVP_test/WT_cleaned-1/"  # 存放未修复的 PDB 文件
OUTPUT_FOLDER = "C:/Users/LENOVO/Desktop/deeplearning/GVP/1192_KUN-GVP_test/WT_cleaned/"  # 输出文件夹

# 确保输出文件夹存在
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

# 获取所有 PDB 文件
pdb_files = [f for f in os.listdir(INPUT_FOLDER) if f.endswith(".pdb")]

# 记录失败的 PDB 文件
failed_pdbs = []

# 遍历所有 PDB 文件
for index, pdb in enumerate(pdb_files, start=1):
    input_pdb = os.path.join(INPUT_FOLDER, pdb)
    repaired_pdb_name = f"{pdb.split('.')[0]}_Repair.pdb"  # FoldX 生成的修复后文件名
    output_pdb = os.path.join(OUTPUT_FOLDER, repaired_pdb_name)

    # 如果已经修复过，跳过
    if os.path.exists(output_pdb):
        print(f"✅ {pdb} 已修复，跳过...")
        continue

    print(f"🚀 {index}/{len(pdb_files)} 正在处理 {pdb} ...")

    # 运行 FoldX 修复
    cmd = [
        FOLDX_PATH,
        "--command=RepairPDB",
        f"--pdb={pdb}",
        f"--output-dir={OUTPUT_FOLDER}"
    ]

    try:
        # 让 FoldX 在后台运行，不设置超时
        process = subprocess.Popen(cmd, cwd=INPUT_FOLDER, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stdout, stderr = process.communicate()  # 等待 FoldX 完成

        # 输出 FoldX 日志，便于调试
        print(f"STDOUT:\n{stdout}")
        print(f"STDERR:\n{stderr}")

        # 检查 FoldX 是否报错
        if "ERROR" in stdout or "ERROR" in stderr:
            print(f"❌ {pdb} 处理失败！")
            failed_pdbs.append(pdb)
            continue

        # 确保修复后的 PDB 存在
        time.sleep(1)  # 等待文件系统更新
        print(f"📂 检查输出文件夹：{OUTPUT_FOLDER}")
        print(f"📜 文件夹内容：{os.listdir(OUTPUT_FOLDER)}")

        if os.path.exists(output_pdb):
            print(f"✅ 修复后的文件：{output_pdb} 存在")
        else:
            print(f"❌ 修复后的文件 {output_pdb} 不存在！")
            failed_pdbs.append(pdb)
            continue

        # 删除多余的 .fxout 文件
        fxout_file = os.path.join(OUTPUT_FOLDER, f"{pdb.split('.')[0]}_Repair.fxout")
        if os.path.exists(fxout_file):
            os.remove(fxout_file)
            print(f"🗑️ 删除了多余的 .fxout 文件：{fxout_file}")

    except Exception as e:
        print(f"⚠ 处理 {pdb} 时出错: {e}")
        failed_pdbs.append(pdb)

# 记录失败的 PDB
if failed_pdbs:
    with open("failed_pdbs.txt", "w") as f:
        f.write("\n".join(failed_pdbs))
    print(f"📜 失败列表已保存到 `failed_pdbs.txt`")

print("🎉 批量修复完成！")


#
# import os
# import subprocess
# import time
# from multiprocessing import Pool, cpu_count
# from tqdm import tqdm
#
# FOLDX_PATH = "/home/zjb/foldx5/foldx"
# INPUT_FOLDER = "/home/zjb/foldx5/WT_cleaned-/"
# OUTPUT_FOLDER = "/home/zjb/foldx5/WT_cleaned_repair"
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)
#
# pdb_files = [f for f in os.listdir(INPUT_FOLDER) if f.endswith(".pdb")]
# failed_pdbs = []
#
# def repair_pdb(pdb):
#     repaired_name = f"{pdb.split('.')[0]}_Repair.pdb"
#     output_pdb = os.path.join(OUTPUT_FOLDER, repaired_name)
#
#     # ✅ 跳过已修复的文件
#     if os.path.exists(output_pdb):
#         fxout = os.path.join(OUTPUT_FOLDER, f"{pdb.split('.')[0]}_Repair.fxout")
#         if os.path.exists(fxout):
#             os.remove(fxout)
#         return None
#
#     cmd = [
#         FOLDX_PATH,
#         "--command=RepairPDB",
#         f"--pdb={pdb}",
#         f"--output-dir={OUTPUT_FOLDER}"
#     ]
#
#     try:
#         process = subprocess.Popen(cmd, cwd=INPUT_FOLDER, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
#         stdout, stderr = process.communicate()
#
#         if process.returncode != 0 or "ERROR" in stdout or "ERROR" in stderr:
#             return pdb
#
#         time.sleep(0.2)
#         if not os.path.exists(output_pdb):
#             return pdb
#
#         fxout = os.path.join(OUTPUT_FOLDER, f"{pdb.split('.')[0]}_Repair.fxout")
#         if os.path.exists(fxout):
#             os.remove(fxout)
#
#     except Exception:
#         return pdb
#
#     return None
#
# # ✅ 并行 + 进度条同步
# results = []
# with Pool(processes=cpu_count()) as pool:
#     for result in tqdm(pool.imap_unordered(repair_pdb, pdb_files), total=len(pdb_files), desc="并行修复中", unit="pdb"):
#         results.append(result)
#
# failed_pdbs = [r for r in results if r is not None]
#
# # 保存失败记录
# if failed_pdbs:
#     with open("failed_pdbs.txt", "w") as f:
#         f.write("\n".join(failed_pdbs))
#
# print("✅ 所有处理完成！失败数量：", len(failed_pdbs))


