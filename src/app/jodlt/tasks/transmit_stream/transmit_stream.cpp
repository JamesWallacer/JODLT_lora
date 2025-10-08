/*************************************************************************************************************************
 * Copyright 2025 WS
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
 * documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
 * WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *************************************************************************************************************************/

 #include "transmit_stream.h"
 #include <thread>
 #include <chrono>
 namespace GryFlux
 {
     std::shared_ptr<DataObject> TransmitStream::process(const std::vector<std::shared_ptr<DataObject>> &inputs)
        // ...existing code...
     {
         if (inputs.size() < 2)
             return nullptr;
 
                size_t total_bytes_sent = 0;
         // inputs[0]: 压缩前景结果
         // inputs[1]: 压缩背景结果
         auto ForeRes = std::dynamic_pointer_cast<DataPackage>(inputs[0]);
         auto BackRes = std::dynamic_pointer_cast<DataPackage>(inputs[1]);
 
         // 默认输出结果向第一个输入对齐
         if (!ForeRes || !BackRes)
         {
             return nullptr;
         }
         auto result = std::dynamic_pointer_cast<DataPackage>(inputs[0]);
         result->set_background(BackRes->get_background(), BackRes->get_background_length());
         // 创建数据包
         result->encoder_stream();
         const uint8_t *stream = result->get_stream();
         const size_t stream_len = result->get_stream_length();
        // 保存码流到本地二进制文件
        {
            std::ofstream ofs("transmit_stream.bin", std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(stream), stream_len);
            ofs.close();
        }
         uint32_t N_packages = stream_len / send_size + (stream_len % send_size == 0 ? 0 : 1);
         for (uint16_t i = 0; i < N_packages; i++)
         {
             int current_send_size = ((i == N_packages - 1) ? (stream_len - i * send_size) : send_size);
             send_buffer_[0] = 0xeb;
             send_buffer_[1] = 0x90;
             send_buffer_[2] = result->get_uav_id() & 0xff;
             // 序号(LE16)
             send_buffer_[3] = i & 0xff;
             send_buffer_[4] = (i >> 8) & 0xff;
            total_bytes_sent += current_send_size;
             // 当前分片长度(LE16)
             send_buffer_[5] = current_send_size & 0xff;
             send_buffer_[6] = (current_send_size >> 8) & 0xff;
             // 总长度(LE32)
             send_buffer_[7] = stream_len & 0xff;
             send_buffer_[8] = (stream_len >> 8) & 0xff;
             send_buffer_[9] = (stream_len >> 16) & 0xff;
             send_buffer_[10] = (stream_len >> 24) & 0xff;
             // 总分片数(LE16)
             send_buffer_[11] = N_packages & 0xff;
             send_buffer_[12] = (N_packages >> 8) & 0xff;
             // 负载
             memcpy(send_buffer_ + 13, stream + i * send_size, current_send_size);
             // 尾
             send_buffer_[current_send_size + 13] = 0xcd;
             send_buffer_[current_send_size + 14] = 0xde;
             serial_->send_buffer(reinterpret_cast<char *>(send_buffer_), current_send_size + 15);
 
             // 根据串口波特率进行节流，避免LoRa模块缓冲溢出
             // 估算串口发送时间：每字节约10位（1起始+8数据+1停止）
            //  int bytes_to_send = current_send_size + 15;
             // 默认115200，若需精确可从配置传入；这里保守等待（每字节约87微秒）
            //  int estimated_us = bytes_to_send * 90; // 90us/字节 ≈ 111kbps
            //  if (estimated_us < 5000) estimated_us = 5000; // 提高到至少5ms
             std::this_thread::sleep_for(std::chrono::milliseconds(100));
         }
         // 分片全部发送完成后，增加帧间隔，给接收端充足时间重组
         std::this_thread::sleep_for(std::chrono::milliseconds(100));
 
    // 结束帧没有有效负载，不计入total_bytes_sent
    LOG.debug("total payload bytes sent: %zu", total_bytes_sent);
         // 发送结束标志
         send_buffer_[0] = 0xeb;
         send_buffer_[1] = 0x90;
         send_buffer_[2] = 0xFF; // 特殊的 UAV_ID 表示结束
         send_buffer_[3] = 0;
         send_buffer_[4] = 0;
         send_buffer_[5] = 0;
         send_buffer_[6] = 0;
         send_buffer_[7] = 0;
         send_buffer_[8] = 0;
         send_buffer_[9] = 0;
         send_buffer_[10] = 0;
         send_buffer_[11] = 0;
         send_buffer_[12] = 0;
         send_buffer_[13] = 0xcd;
         send_buffer_[14] = 0xde;
         serial_->send_buffer(reinterpret_cast<char *>(send_buffer_), 15);
 
         LOG.trace("send size: %d back size: %d fore size: %d obj nums: %d time: %d",
                   stream_len,
                   result->get_background_length(),
                   result->get_foreground_length(),
                   result->get_obj_num(),
                   result->get_timestamp());
         LOG.trace("h: [%f %f %f]", result->get_homography().h[0], result->get_homography().h[1], result->get_homography().h[2]);
         LOG.trace("   [%f %f %f]", result->get_homography().h[3], result->get_homography().h[4], result->get_homography().h[5]);
         LOG.trace("   [%f %f %f]", result->get_homography().h[6], result->get_homography().h[7], result->get_homography().h[8]);
         return result;
     }
 }
 