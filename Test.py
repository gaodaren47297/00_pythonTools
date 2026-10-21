import itertools
import time
import zipfile


def brute_force_zip(zip_path, min_len, max_len, chars):
  try:
    zip_file = zipfile.ZipFile(zip_path)
  except FileNotFoundError:
    print(f"[-] 找不到压缩文件: {zip_path}")
    return
  except zipfile.BadZipFile:
    print("[-] 错误：该文件不是有效的 ZIP 文件。")
    return

  print(f"[*] 开始对文件进行暴力破解: {zip_path}")
  print(f"[*] 字符集: {chars}")
  print(f"[*] 密码长度范围: {min_len} 到 {max_len} 位")

  start_time = time.time()
  attempts = 0

  # 遍历指定的长度范围
  for length in range(min_len, max_len + 1):
    # 生成所有可能的组合
    for guess in itertools.product(chars, repeat=length):
      password = "".join(guess)
      attempts += 1

      try:
        zip_file.extractall(path="./extracted_files", pwd=password.encode("utf-8"))
        elapsed_time = time.time() - start_time
        print("\n" + "=" * 40)
        print(f"[+] 成功找到密码！")
        print(f"[+] 正确密码是: {password}")
        print(f"[+] 总尝试次数: {attempts}")
        print(f"[+] 耗时: {elapsed_time:.2f} 秒")
        print(f"[+] 文件已解压到 ./extracted_files")
        print("=" * 40)
        zip_file.close()
        return True
      except Exception:
        if attempts % 5000 == 0:
          elapsed = time.time() - start_time
          speed = attempts / elapsed if elapsed > 0 else 0
          print(
              f"[*] 已尝试 {attempts} 次 | 当前密码: {password} | 速度:"
              f" {speed:.0f} 次/秒",
              end="\r",
          )
        continue

  print("\n[-] 遍历结束，未找到匹配的密码。")
  zip_file.close()
  return False


if __name__ == "__main__":
  # 替换为你的压缩包路径
  target_zip = "/home/gp/桌面/2681火烟/fire/fire_smoke.zip"

  # 可选的字符集：
  # 纯数字: "0123456789"
  # 小写字母: "abcdefghijklmnopqrstuvwxyz"
  # 混合: "abcdefghijklmnopqrstuvwxyz0123456789"
  charset = "abcdefghijklmnopqrstuvwxyz0123456789"

  # 设置密码的最小长度和最大长度（建议从小范围开始，比如 4 到 6 位）
  min_length = 4
  max_length = 6

  brute_force_zip(target_zip, min_length, max_length, charset)