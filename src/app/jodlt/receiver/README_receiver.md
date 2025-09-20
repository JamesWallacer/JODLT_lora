# LoRa 接收端使用说明

## 功能概述

这个 C++ 接收端程序用于在另一台 Orin 设备上接收通过 LoRa 传输的分片数据，并自动重组为完整的帧数据。

## 主要特性

- **自动分片重组**：接收发送端的分片数据包，按序号重组为完整帧
- **数据验证**：检查帧头、帧尾、长度等字段确保数据完整性
- **统计信息**：实时显示接收统计，包括帧数、包数、丢失包数等
- **文件保存**：将重组后的完整帧保存为二进制文件
- **超时处理**：自动清理超时的未完成帧

## 编译

```bash
cd /root/wxk/JODLT
mkdir build && cd build
cmake ..
make -j$(nproc)
```

编译完成后，接收端可执行文件位于：`build/src/app/jodlt/receiver/lora_receiver`

## 使用方法

### 基本用法

```bash
# 使用默认参数（/dev/ttyTHS1, 115200 baud, ./received_data 输出目录）
./lora_receiver

# 指定串口设备和波特率
./lora_receiver /dev/ttyTHS1 115200

# 指定串口设备、波特率和输出目录
./lora_receiver /dev/ttyTHS1 115200 ./my_received_data
```

### 参数说明

1. **串口设备**（可选，默认：`/dev/ttyTHS1`）
   - 指定 LoRa 模块连接的串口设备
   - 常见设备：`/dev/ttyTHS1`, `/dev/ttyUSB0`, `/dev/ttyACM0`

2. **波特率**（可选，默认：`115200`）
   - 串口通信波特率，需与发送端一致
   - 支持：9600, 19200, 38400, 57600, 115200

3. **输出目录**（可选，默认：`./received_data`）
   - 重组后的完整帧数据保存目录
   - 程序会自动创建目录

### 输出文件命名

重组后的文件按以下格式命名：
```
frame_uav{UAV_ID}_{YYYYMMDD_HHMMSS}_{毫秒}_{总字节数}bytes.bin
```

例如：`frame_uav1_20250101_143022_456_2048bytes.bin`

## 运行示例

```bash
# 启动接收端
./lora_receiver /dev/ttyTHS1 115200 ./received_data

# 输出示例：
LoRa Receiver Starting...
Device: /dev/ttyTHS1
Baudrate: 115200
Output directory: ./received_data
Press Ctrl+C to stop
LoRa Receiver started on /dev/ttyTHS1 @ 115200 baud

Frame completed: UAV=1, Length=2048, Packets=11
Saved frame to: ./received_data/frame_uav1_20250101_143022_456_2048bytes.bin

=== LoRa Receiver Statistics ===
Total frames received: 5
Total packets received: 55
Lost packets: 0
Corrupted frames: 0
================================
```

## 统计信息说明

- **Total frames received**：成功重组的完整帧数量
- **Total packets received**：接收到的数据包总数
- **Lost packets**：丢失的数据包数量
- **Corrupted frames**：因长度不匹配等原因损坏的帧数量

## 数据包格式

接收端按照发送端的数据包格式进行解析：

### 数据包结构（13字节开销 + 数据）
- **帧头**（2字节）：`0xEB 0x90`
- **UAV ID**（1字节）：无人机标识
- **分片序号**（1字节）：当前分片序号（0开始）
- **分片总数**（1字节）：总分片数
- **当前分片长度**（2字节）：当前分片数据长度（小端序）
- **总长度**（4字节）：完整帧总长度（小端序）
- **数据**（可变长度）：实际数据内容
- **帧尾**（2字节）：`0xCD 0xDE`

## 故障排除

### 常见问题

1. **串口权限问题**
   ```bash
   # 添加用户到 dialout 组
   sudo usermod -a -G dialout $USER
   # 重新登录或重启
   ```

2. **串口设备不存在**
   ```bash
   # 检查可用串口设备
   ls /dev/tty*
   # 或使用 dmesg 查看新连接的设备
   dmesg | grep tty
   ```

3. **数据接收异常**
   - 检查波特率是否与发送端一致
   - 确认 LoRa 模块连接正常
   - 检查天线和信号强度

4. **文件保存失败**
   - 检查输出目录权限
   - 确保磁盘空间充足

### 调试模式

如需更详细的调试信息，可以修改代码中的日志级别，或添加额外的调试输出。

## 性能优化

- 接收端使用异步读取，避免阻塞
- 自动清理超时的未完成帧，防止内存泄漏
- 支持大文件传输（最大1MB单帧）
- 统计信息每10秒更新一次，避免频繁输出

## 注意事项

1. 确保发送端和接收端的串口参数一致
2. LoRa 传输距离和信号质量会影响接收效果
3. 大文件传输时注意 LoRa 模块的缓冲区限制
4. 建议在稳定的网络环境下进行测试
