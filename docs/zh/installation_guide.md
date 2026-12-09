# 安装指南

## 环境要求

在使用ISA-L EC特性之前，根据使用优化版本不同，对处理器和指令有不同的要求，详见下表。

| 优化版本       | 依赖指令                    | 处理器        |
| -------------- | --------------------------- | ------------- |
| CRC32C六路并行 | CRC32                       | 鲲鹏920新型号处理器 |
| 标向量混合     | CRC32、SVPMULL（SVE指令集） | 鲲鹏950处理器 |

## 下载源码

- 直接拉取优化分支源码。

```bash
git clone -b dev-isal_2.31_for_arm https://gitcode.com/boostkit/isa-l.git
```

- 或者从GitHub下载源码后合入优化补丁：

```bash
git clone -b v2.31.1 https://github.com/intel/isa-l.git
cd isa-l
wget https://api.gitcode.com/api/v5/repos/boostkit/isa-l/raw/arm-for-ec-crc32c-optimization.patch?ref=master -O arm-for-ec-crc32c-optimization.patch
patch -p1 < arm-for-ec-crc32c-optimization.patch
```

## 编译安装

```bash
./autogen.sh
./configure --prefix=/usr --libdir=/usr/lib64 \
    --enable-crc32c-dispatcher=cache_hit \
    --enable-ring-protocol \
    CFLAGS="-g -O3 -march=armv8.2-a+sha3"
make -j
make install
```

### 关于`--enable-crc32c-dispatcher`配置的说明

- 使用`--enable-crc32c-dispatcher=cache_hit`可启用对缓存命中友好的CRC32C计算。
- 使用`--enable-crc32c-dispatcher=cache_miss`可启用对缓存未全命中友好的CRC32C计算。
- 默认为缓存未全命中友好的CRC32C计算。

### 关于`--enable-ring-protocol`配置的说明

- 使用`--enable-ring-protocol`可启用环域优化算法，支持`10+1`、`4+2`、`8+3`三种数据块与校验块配比；其他配比沿用原有优化路径。
- 环域算法与原生算法的编解码矩阵不同。编码和解码时需使用配套算法，原生算法生成的校验块无法使用环域算法进行数据恢复。

### 关于`CFLAGS`配置的说明

上述编译示例使用鲲鹏920新型号处理器的配置。请根据目标处理器选择相应的编译选项：

| 目标处理器 | 编译选项 |
| ---------- | -------- |
| 鲲鹏920新型号处理器 | `CFLAGS="-g -O3 -march=armv8.2-a+sha3"` |
| 鲲鹏950处理器 | `CFLAGS="-g -O3 -march=armv9-a+sve2"` |

### 安全编译免责声明

本项目相关代码由华为开发并贡献至上游开源社区仓库。项目使用的编译脚本由开源社区提供和维护，非华为开发或维护。编译脚本的实现逻辑、编译规则及后续更新维护由开源社区负责。

用户在代码编译构建时，推荐启用安全编译选项（如栈保护、ASLR、RELRO、NX等）进行构建，以规避缓冲区溢出、代码注入等安全风险。默认构建脚本仅用于基础验证，不保证满足所有场景的安全合规要求。

## 修订记录

| 文档版本 | 发布日期   | 修改说明 |
| -------- | ---------- | -------- |
| 02       | 2026-12-30 | 补充环域优化的编译配置及处理器选项说明。 |
| 01       | 2026-06-30 | 第一次正式发布。 |
