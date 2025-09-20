# JODLT(Joint object detection, localization, and transmission)

## Introduction

1. [GryFlux 框架介绍](docs/streaming_guide.md)

## Requirements

- JetPack 6.0 Rev2
- OpenCV 4.5.4 或更高
- CMake 3.15 或更高
- GCC 9.0 或更高
- nlohmann_json 3.9.0 或更高
- libpcap-dev
- libeigen3-dev

## Installation

1. 安装系统依赖

```bash
# 安装基础开发工具
sudo apt update
sudo apt install -y build-essential cmake git pkg-config

# 安装libpcap
sudo apt install -y libpcap-dev

# 安装libeigen3
sudo apt install -y libeigen3-dev

# 安装nlohmann_json (JSON库)
sudo apt install -y nlohmann-json3-dev

# 安装ZeroMq 
sudo apt install -y libzmq3-dev
```

2. 确保 JetPack 6.0 Rev2 已安装

3. 克隆仓库并编译

```bash
# 克隆仓库
git clone https://github.com/yourusername/jodlt.git
cd jodlt

# 创建build目录并编译
mkdir build && cd build
cmake ..
make -j$(nproc)
make install
```

4. 准备模型和数据
   - 将所需模型文件放置在`models/`目录下
   - 将测试数据放置在`data/`目录下

## Usage

1. 配置参数
   编辑`config.json`文件，根据您的需求设置参数：

   - 模型路径配置
   - 检测和跟踪阈值
   - 图像处理参数
   - 流水线线程数
   - 数据输入路径

2. 运行程序

```bash
# 基本运行方式
./jodlt config.json

# 如果需要自定义配置文件路径, 如
/root/wxk/JODLT/build/src/app/jodlt/jodlt /root/wxk/JODLT/src/app/jodlt/config_jodlt.json
```

3. 输出结果
   - 处理后的结果将保存在 logs 目录下
   - 可以通过启用 config.json 中的`enable_profiling`来获取性能分析数据

## Results


接收端

# 基本用法（默认参数）
./build/src/app/jodlt/receiver/lora_receiver

# 指定参数
./build/src/app/jodlt/receiver/lora_receiver /dev/ttyTHS1 115200 ./received_data
