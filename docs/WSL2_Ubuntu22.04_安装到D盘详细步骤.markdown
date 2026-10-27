# Windows 基于 WSL2 安装 Ubuntu 22.04（安装到 D 盘）完整操作指南

> 目标：在 Windows 中通过 WSL2 安装 Ubuntu 22.04，并将发行版及后续安装内容放在 **D 盘**，尽量不占用 C 盘空间。  
> 本文包含两大部分：
>
> 1. **Windows 中安装与使用 WSL 的具体操作说明**（从零开始点哪里、敲什么命令）
> 2. **把 Ubuntu 放到 D 盘、并保证后续安装不占 C 盘** 的方案

---

# 第一部分：Windows 中安装 WSL 的具体操作说明

## 0. 你将得到什么

安装完成后，你可以：

- 在 Windows 里打开一个真正的 Ubuntu 22.04 终端
- 用 `apt`、`pip`、`git`、`python` 等 Linux 工具
- 在资源管理器中访问 `\\wsl$\Ubuntu-22.04\`
- 用 Cursor / VS Code 的「Remote - WSL」在 Linux 环境里写代码

---

## 1. 环境检查（安装前必做）

### 1.1 确认 Windows 版本

1. 按键盘 `Win + R`
2. 输入 `winver`，回车
3. 查看弹窗中的版本信息

要求：

- **Windows 10**：版本 **2004** 及以上（内部版本 19041+）
- **Windows 11**：任意正式版均可（推荐）

若版本过旧，请先通过「设置 → Windows 更新」升级系统。

### 1.2 确认 D 盘可用空间

1. 打开「此电脑」
2. 查看 **D:** 剩余空间
3. 建议至少预留 **20GB** 以上（后期装开发工具会更大，40GB+ 更稳妥）

### 1.3 确认 CPU 虚拟化已开启

#### 方法一：任务管理器查看（最简单）

1. 按 `Ctrl + Shift + Esc` 打开任务管理器
2. 切到「**性能**」页
3. 点左侧「**CPU**」
4. 看右下角「**虚拟化**」：
   - 显示 **已启用** → 可以继续
   - 显示 **已禁用** → 需要进 BIOS 开启（见下）

#### 方法二：进 BIOS/UEFI 开启（若显示已禁用）

不同品牌菜单位置不同，常见名称：

- Intel：`Intel Virtualization Technology` / `VT-x` / `Intel VT`
- AMD：`SVM Mode` / `AMD-V`

大致步骤：

1. 重启电脑
2. 开机时按 `Del` / `F2` / `F10` / `Esc`（以主板/品牌提示为准）进入 BIOS
3. 找到 Virtualization 相关项，设为 **Enabled**
4. 保存退出（通常 `F10` → Yes）

### 1.4 以管理员身份打开 PowerShell（后文简称「管理员 PowerShell」）

任选一种：

**方式 A（推荐）**

1. 按 `Win` 键，输入 `PowerShell`
2. 在「Windows PowerShell」上 **右键**
3. 选择「**以管理员身份运行**」
4. 若弹出 UAC，点「是」

**方式 B**

1. 按 `Win + X`
2. 选择「终端(管理员)」或「Windows PowerShell (管理员)」

成功标志：窗口标题含「管理员」，提示符类似：

```text
PS C:\Windows\System32>
```

> 后文凡写「管理员 PowerShell」，都按本节操作打开。

---

## 2. 在 Windows 中启用 WSL 功能（两种做法任选）

### 2.1 做法一：命令行启用（推荐，可复制执行）

在 **管理员 PowerShell** 中，依次执行：

```powershell
# 1）启用「适用于 Linux 的 Windows 子系统」
dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart

# 2）启用「虚拟机平台」（WSL2 必需）
dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart
```

期望结果：两条命令都提示操作成功（`The operation completed successfully.` 或中文「操作成功完成」）。

然后 **必须重启电脑**：

```powershell
Restart-Computer
```

也可手动：开始菜单 → 电源 → 重新启动。

### 2.2 做法二：图形界面启用（不习惯命令时用）

1. 按 `Win + R`，输入 `optionalfeatures`，回车  
   （或：设置 → 应用 → 可选功能 → 更多 Windows 功能）
2. 在「Windows 功能」窗口中勾选：
   - ✅ **适用于 Linux 的 Windows 子系统**
   - ✅ **虚拟机平台**
3. 点「确定」，等待应用完成
4. 按提示 **重启电脑**

> 可选但不强制：`Hyper-V`（部分功能会用到；家庭版可能没有该项，不影响基础 WSL2）。

---

## 3. 安装 / 更新 WSL，并设为 WSL2

电脑重启后，再次打开 **管理员 PowerShell**，执行：

```powershell
# 查看当前 WSL 状态
wsl --status

# 如果提示未安装，执行命令
wsl.exe --install
#提示没有分发
#适用于 Linux 的 Windows 子系统没有已安装的分发。
#可按照以下说明安装分发来解决此问题:
#使用 'wsl.exe --list --online' 列出可用的分发
#和 'wsl.exe --install <Distro>' 进行安装。
#例如按照：
Ubuntu22.04： wsl.exe --install Ubuntu-22.
# 默认使用 WSL 2
wsl --set-default-version 2

# 更新 WSL（从微软获取最新组件）
wsl --update

# 查看 WSL 版本信息（很有用）
wsl --version
```

### 3.1 如何看输出是否正常

- `wsl --set-default-version 2` 成功：提示已将默认版本设为 2
- `wsl --version` 能打印出 WSL、内核、WSLg 等版本号 → 说明较新
- 若提示找不到 `wsl` 命令：
  1. 确认已重启
  2. 确认第 2 节功能已启用
  3. 再执行一次 `wsl --update`

### 3.2 若提示需要 Linux 内核更新包

按提示安装，或：

1. 浏览器打开微软 WSL 安装文档（搜索：`WSL2 Linux kernel update package`）
2. 下载并安装内核更新 MSI
3. 再执行：

```powershell
wsl --set-default-version 2
wsl --update
```

---

## 4. 查看可安装的 Linux 发行版

管理员 PowerShell：

```powershell
wsl --list --online
```

或简写：

```powershell
wsl -l -o
```

在列表中找到类似：

```text
Ubuntu-22.04    Ubuntu 22.04 LTS
```

记下 **Name** 列名称（安装时要用），常见为：`Ubuntu-22.04`。

---

## 5. 安装 Ubuntu 22.04（Windows 侧完整操作）

> 本节先讲「如何装上 Ubuntu」。  
> **装到 D 盘** 请务必继续看「第二部分」。  
> 若 C 盘很紧张，建议直接做第二部分的方式 A 或方式 B，不要只停在本节默认安装。

### 5.1 命令行安装（推荐）

管理员 PowerShell：

```powershell
wsl --install -d Ubuntu-22.04 --web-download
```

说明：

- `-d Ubuntu-22.04`：指定发行版
- `--web-download`：尽量走网络直下，减少对 Microsoft Store 的依赖

安装过程可能需要几分钟到十几分钟，保持网络畅通。

### 5.2 使用 Microsoft Store 安装（备选）

1. 打开 Microsoft Store（微软商店）
2. 搜索：`Ubuntu 22.04`
3. 选择 **Ubuntu 22.04.x LTS**
4. 点「获取 / 安装」
5. 安装完成后点「打开」，或在开始菜单搜索 `Ubuntu 22.04` 启动

### 5.3 首次启动：创建 Linux 用户

第一次打开 Ubuntu 窗口时：

1. 等待「Installing, this may take a few minutes...」结束
2. 提示 `Enter new UNIX username:`  
   → 输入用户名（建议小写英文，如 `admin` / `dev`），回车  
   → **不要用空格、不要用纯数字开头**
3. 提示 `New password:`  
   → 输入密码（输入时不显示字符，属正常），回车
4. 提示 `Retype new password:`  
   → 再输一次，回车
5. 成功后会出现类似：

```text
username@DESKTOP-XXXX:~$
```

这就是 Ubuntu 的 shell 提示符。

### 5.4 第一次进入后建议立刻执行的命令

在 Ubuntu 终端中：

```bash
# 更新软件源与已装软件
sudo apt update
sudo apt upgrade -y

# 安装常用基础工具（按需）
sudo apt install -y git curl wget vim build-essential ca-certificates
```

`sudo` 会要求输入刚才设置的密码（同样不回显）。

### 5.5 退出 Ubuntu / 关闭 WSL

在 Ubuntu 里退出当前会话：

```bash
exit
```

在 Windows（PowerShell）中关闭所有 WSL 实例：

```powershell
wsl --shutdown
```

> `wsl --shutdown` 会关掉所有发行版，适合迁移、压缩磁盘前使用。

---

## 6. Windows 日常使用 WSL 的操作指南

### 6.1 如何启动 Ubuntu

任选其一：

1. **开始菜单** 搜索 `Ubuntu 22.04` 并打开
2. PowerShell / CMD 输入：

```powershell
wsl
```

或指定发行版：

```powershell
wsl -d Ubuntu-22.04
```

3. **Windows Terminal**（推荐长期使用）
   - 安装「Windows Terminal」（商店可搜）
   - 打开后，标题栏下拉箭头 → 选择 `Ubuntu-22.04`
   - 可在终端设置里把默认配置文件改成 Ubuntu

### 6.2 查看已安装发行版与版本（WSL1 / WSL2）

PowerShell：

```powershell
wsl -l -v
```

示例输出：

```text
  NAME            STATE           VERSION
* Ubuntu-22.04    Running         2
```

- `VERSION` 应为 `2`
- 若是 `1`，可转换：

```powershell
wsl --shutdown
wsl --set-version Ubuntu-22.04 2
```

### 6.3 在 Windows 与 Ubuntu 之间互访文件

| 方向 | 怎么访问 |
|------|----------|
| Windows → Ubuntu 文件 | 资源管理器地址栏输入：`\\wsl$\Ubuntu-22.04\home\你的用户名` |
| Ubuntu → D 盘 | Ubuntu 内路径：`/mnt/d/` |
| Ubuntu → C 盘 | Ubuntu 内路径：`/mnt/c/`（能用，但大项目不建议长期放这里） |

示例（Ubuntu 内）：

```bash
ls /mnt/d/
cd /mnt/d/Projects
```

示例（Windows 资源管理器）：

```text
\\wsl$\Ubuntu-22.04\home\你的用户名
```

### 6.4 在 Ubuntu 里运行 Windows 程序（可选）

WSL 一般可直接调用 Windows 可执行文件，例如：

```bash
notepad.exe
explorer.exe .
```

### 6.5 在 Windows 里运行 Linux 命令（不进入交互壳）

PowerShell：

```powershell
wsl -d Ubuntu-22.04 -- uname -a
wsl -d Ubuntu-22.04 -- lsb_release -a
wsl -d Ubuntu-22.04 -- ls /home
```

### 6.6 设置默认发行版

若安装了多个 Linux：

```powershell
wsl --set-default Ubuntu-22.04
```

之后直接敲 `wsl` 就会进 Ubuntu 22.04。

### 6.7 停止某个发行版 / 全部停止

```powershell
# 停止指定发行版
wsl -t Ubuntu-22.04

# 停止全部 WSL
wsl --shutdown
```

### 6.8 卸载某个发行版（危险操作）

```powershell
wsl --unregister Ubuntu-22.04
```

> 会删除该发行版全部数据。执行前务必备份（见第二部分导出步骤）。

### 6.9 搭配 Cursor / VS Code 使用（推荐）

1. 在 Windows 安装 Cursor 或 VS Code
2. 安装扩展：**WSL**（Microsoft 的 Remote - WSL）
3. 打开命令面板（`Ctrl + Shift + P`）
4. 选择：`WSL: Connect to WSL` 或 `WSL: Connect to WSL using Distro...` → `Ubuntu-22.04`
5. 在 WSL 窗口中打开项目文件夹（建议项目在 Ubuntu 家目录或 `/mnt/d/...`）

---

## 7. Windows 侧常见问题排查

### 7.1 `WslRegisterDistribution failed` / 错误 0x800701bc

内核过旧。执行：

```powershell
wsl --update
```

仍不行则安装「WSL2 Linux 内核更新包」，然后重启。

### 7.2 `请启用虚拟机平台组件` / 虚拟化相关错误

1. 确认 BIOS 虚拟化已开启（见 1.3）
2. 确认「虚拟机平台」已勾选（见第 2 节）
3. 重启后再试

### 7.3 `wsl` 不是内部或外部命令

- 功能未启用或未重启
- 用管理员 PowerShell 再执行一次启用命令并重启

### 7.4 商店打不开 / 无法从商店安装

改用：

```powershell
wsl --install -d Ubuntu-22.04 --web-download
```

### 7.5 安装很慢或失败

- 检查网络/代理
- 换手机热点试一次
- 使用 `--web-download`
- 或改用第二部分「方式 B」从已有环境迁移

### 7.6 忘记 Linux 密码

管理员 PowerShell：

```powershell
wsl -d Ubuntu-22.04 -u root
```

进入后：

```bash
passwd 你的用户名
exit
```

再正常启动即可用新密码。

### 7.7 提示发行版已存在

```powershell
wsl -l -v
```

若已有 `Ubuntu-22.04`，可直接启动；若要重装，先备份再 `wsl --unregister Ubuntu-22.04`。

---

# 第二部分：把 Ubuntu 安装到 D 盘（节省 C 盘）

## 一、先弄清空间逻辑（很重要）

| 内容 | 放哪 | 说明 |
|------|------|------|
| WSL 发行版根系统（`.vhdx`） | **D 盘** | Ubuntu 几乎全部内容都在这里 |
| `apt install` / 用户软件 | **自动进该 vhdx** | 只要发行版在 D 盘，就占 D 盘 |
| Windows 侧 `wsl.exe` 等系统组件 | C 盘（很小） | 无法避免，通常几 MB～几百 MB |
| 可选：项目代码 | `D:\...` 或 `\\wsl$\...` | 大项目建议放 D 盘目录，再挂进 WSL |

只要把 **发行版安装目录** 放到 D，后续 Ubuntu 内安装基本不会挤占 C。

---

## 二、准备工作（D 盘目录）

在 **管理员 PowerShell** 中执行：

```powershell
New-Item -ItemType Directory -Force -Path "D:\WSL\Ubuntu-22.04"
New-Item -ItemType Directory -Force -Path "D:\WSL\backup"
```

用资源管理器确认已出现：

- `D:\WSL\Ubuntu-22.04`
- `D:\WSL\backup`

---

## 三、选择安装路径方案

先查看 WSL 是否支持直接指定目录：

```powershell
wsl --version
wsl --help | Select-String -Pattern "location"
```

- 若帮助信息里出现 `--location` → 可用 **方式 A**
- 若没有 → 用 **方式 B（导出/导入，兼容性最好）**

---

## 四、方式 A：直接安装到 D 盘（新版 WSL）

管理员 PowerShell：

```powershell
wsl --list --online
wsl --install -d Ubuntu-22.04 --web-download --location "D:\WSL\Ubuntu-22.04"
```

安装结束后：

1. 按提示创建 Linux 用户名和密码（同第一部分 5.3）
2. 验证：

```powershell
wsl -l -v
wsl -d Ubuntu-22.04
```

3. 在资源管理器确认存在：

`D:\WSL\Ubuntu-22.04\ext4.vhdx`

若报错「未知选项 / location」，改走方式 B。

---

## 五、方式 B：先安装再迁移到 D 盘（强烈推荐，兼容性最好）

### B1. 先正常安装（可能暂时在 C）

```powershell
wsl --install -d Ubuntu-22.04 --web-download
```

或从 Microsoft Store 安装 **Ubuntu 22.04 LTS**。

首次启动，设好用户名密码，然后：

```bash
exit
```

记下你的 Linux 用户名（后面 B5 要用）。

### B2. 导出到 D 盘

管理员 PowerShell：

```powershell
wsl --shutdown
wsl --export Ubuntu-22.04 "D:\WSL\backup\Ubuntu-22.04.tar"
```

说明：

- 导出可能要几分钟
- `D:\WSL\backup\Ubuntu-22.04.tar` 可能有数 GB
- 可用资源管理器看该文件是否生成、大小是否大于 0

### B3. 注销原发行版（释放 C 盘占用）

**确认 tar 备份已成功之后**再执行：

```powershell
wsl --unregister Ubuntu-22.04
```

> 注销会删除原位置数据。没有备份不要执行。

### B4. 从 D 盘重新导入

```powershell
wsl --import Ubuntu-22.04 "D:\WSL\Ubuntu-22.04" "D:\WSL\backup\Ubuntu-22.04.tar" --version 2
```

参数含义：

1. `Ubuntu-22.04`：发行版名称
2. `D:\WSL\Ubuntu-22.04`：安装目录（vhdx 放这里）
3. `...\Ubuntu-22.04.tar`：备份文件
4. `--version 2`：使用 WSL2

### B5. 恢复默认登录用户（很关键）

导入后默认常以 `root` 登录。

```powershell
wsl -d Ubuntu-22.04 -u root
```

在 Ubuntu 里执行（把 `你的用户名` 换成 B1 创建的用户名）：

```bash
echo -e "[user]\ndefault=你的用户名" > /etc/wsl.conf
cat /etc/wsl.conf
exit
```

Windows 侧：

```powershell
wsl --shutdown
wsl -d Ubuntu-22.04
```

提示符应类似 `你的用户名@...`，而不是 `root@...`。

### B6. 确认位置与清理备份

```powershell
wsl -l -v
Get-ChildItem "D:\WSL\Ubuntu-22.04"
```

应看到 `ext4.vhdx`。确认 Ubuntu 可正常使用后，可删除备份省空间：

```powershell
Remove-Item "D:\WSL\backup\Ubuntu-22.04.tar"
```

---

## 六、设为默认发行版（可选）

```powershell
wsl --set-default Ubuntu-22.04
```

之后直接 `wsl` 即进入该 Ubuntu。

---

## 七、保证“以后装的东西也在 D 盘”

发行版已在 D 盘时，下面这些都会进 `ext4.vhdx`（D 盘）：

- `sudo apt update && sudo apt install ...`
- `/usr`、`/var`、`/home` 等
- `pip` / `conda` / `nvm` 装到用户目录或系统目录的内容

### 7.1 大项目不要放在 `/mnt/c/...`

跨盘（尤其访问 C:）又慢又容易占 C。推荐：

- 数据/代码放：`D:\Projects\xxx`
- WSL 内访问：`/mnt/d/Projects/xxx`

或在 Ubuntu 里把工作目录放在 `~/projects`（同样在 D 的 vhdx 里）。

Windows 可先建目录：

```powershell
New-Item -ItemType Directory -Force -Path "D:\Projects"
```

### 7.2 Docker（若使用 Docker Desktop）

Docker Desktop 的磁盘镜像也容易很大：

1. 打开 Docker Desktop
2. Settings → Resources → Advanced（或 Disk image location）
3. 把磁盘镜像改到：`D:\Docker\`
4. 确保使用 WSL2 后端

### 7.3 控制 vhdx 膨胀（可选）

WSL 磁盘会随使用变大，删文件后不会自动缩小。需要时：

```powershell
wsl --shutdown
diskpart
```

进入 diskpart 后依次执行：

```text
select vdisk file="D:\WSL\Ubuntu-22.04\ext4.vhdx"
compact vdisk
exit
```

### 7.4 限制内存/CPU，并把 swap 放到 D 盘

1. 按 `Win + R`，输入：

```text
%UserProfile%
```

2. 在该文件夹新建或编辑文件：`.wslconfig`（注意前面有点，扩展名是无）
3. 写入：

```ini
[wsl2]
memory=8GB
processors=4
swap=4GB
swapFile=D:\\WSL\\swap.vhdx
```

4. 保存后执行：

```powershell
wsl --shutdown
```

再启动 WSL 生效。`swapFile` 指到 D，避免 swap 占 C。

---

## 八、安装成功验收清单

在 PowerShell 执行：

```powershell
wsl -l -v
wsl -d Ubuntu-22.04 -- uname -a
wsl -d Ubuntu-22.04 -- lsb_release -a
Get-Item "D:\WSL\Ubuntu-22.04\ext4.vhdx" | Select-Object FullName, Length, LastWriteTime
```

在 Ubuntu 内执行：

```bash
df -h
pwd
whoami
```

全部正常且 `ext4.vhdx` 位于 `D:\WSL\Ubuntu-22.04\`，即告完成。

---

## 九、推荐最终目录结构

```text
D:\WSL\
  Ubuntu-22.04\
    ext4.vhdx          ← Ubuntu 本体（含以后 apt/pip 等）
  backup\              ← 导出备份（用完可删）
  swap.vhdx            ← 可选 swap
D:\Projects\           ← 可选：Windows/WSL 共享大项目
D:\Docker\             ← 可选：Docker 磁盘
```

---

## 十、端到端操作总流程（按顺序做）

### 阶段 A：Windows 开启 WSL

1. 检查 Win 版本、D 盘空间、CPU 虚拟化
2. 管理员 PowerShell 启用 WSL + 虚拟机平台
3. 重启
4. `wsl --set-default-version 2` → `wsl --update` → `wsl --version`

### 阶段 B：安装 Ubuntu 到 D 盘

5. 创建 `D:\WSL\Ubuntu-22.04` 与 `D:\WSL\backup`
6. 优先方式 A（`--location`）；不行则方式 B（导出 → 注销 → 导入）
7. 配置 `/etc/wsl.conf` 默认用户（方式 B 必做）
8. 确认 `ext4.vhdx` 在 D 盘

### 阶段 C：日常使用与空间策略

9. 用 Windows Terminal / `wsl -d Ubuntu-22.04` 进入系统
10. `sudo apt update && sudo apt upgrade -y`
11. 大项目放 `D:\Projects` 或 `~/projects`
12. Docker / swap 也指向 D 盘
13. 可选配置 `%UserProfile%\.wslconfig`

---

## 十一、补充说明

- 若 `wsl --install ... --location` 报未知选项，说明当前 WSL 版本较旧，请使用 **方式 B（导出/导入）**。
- 可先执行 `wsl --version` 查看 WSL 版本，再决定用方式 A 还是 B。
- 导入后务必设置默认用户，否则每次会以 `root` 登录。
- Windows 系统组件本身仍在 C 盘，体积通常很小；真正占空间的是 `ext4.vhdx`，务必放在 D 盘。

---

## 附录：常用命令速查

### Windows PowerShell

```powershell
wsl --status
wsl --version
wsl -l -o
wsl -l -v
wsl -d Ubuntu-22.04
wsl --shutdown
wsl -t Ubuntu-22.04
wsl --set-default Ubuntu-22.04
wsl --set-default-version 2
wsl --update
wsl --export Ubuntu-22.04 "D:\WSL\backup\Ubuntu-22.04.tar"
wsl --import Ubuntu-22.04 "D:\WSL\Ubuntu-22.04" "D:\WSL\backup\Ubuntu-22.04.tar" --version 2
wsl --unregister Ubuntu-22.04
```

### Ubuntu 终端

```bash
sudo apt update
sudo apt upgrade -y
sudo apt install -y git curl wget vim build-essential
cd /mnt/d/
ls /mnt/d/
exit
```
