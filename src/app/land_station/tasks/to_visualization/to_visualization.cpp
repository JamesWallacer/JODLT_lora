/*************************************************************************************************************************
 * Copyright 2025 Grifcc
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

 #include "to_visualization.h"
 namespace GryFlux
 {
     struct BboxWithUid
     {
         Bbox rect;
         uint8_t uid;
     };
         
     std::shared_ptr<DataObject> ToVisualization::process(const std::vector<std::shared_ptr<DataObject>> &inputs)
     {
         auto result = std::dynamic_pointer_cast<DataPackage>(inputs[0]);
         if (!result)
         {
             return nullptr;
         }
 
         uint8_t uav_id = result->get_uav_id();
         const cv::Mat rgb_img = result->get_rgb();
         std::vector<ObjectInfo> obj_info = result->get_object_info();
 
         std::vector<BboxWithUid> rects;
         std::transform(obj_info.begin(), obj_info.end(), std::back_inserter(rects),
                        [](const ObjectInfo &obj)
                        { 
                            return BboxWithUid{obj.rect, obj.uid}; 
                        });        
 
         if (rgb_img.empty() || rgb_img.channels() != 1)
         {
             std::cout << "error, rgb_img is empty or channels is not 1" << std::endl;
             return nullptr;
         }
 
         const uint8_t *stream = rgb_img.data;
         const size_t stream_len = rgb_img.total() * rgb_img.elemSize();
 
         // 目标框字节数
         size_t rect_data_size = rects.size() * sizeof(BboxWithUid);
         std::vector<uint8_t> rect_buffer(rect_data_size);
 
         if (!rects.empty())
         {
             memcpy(rect_buffer.data(), rects.data(), rect_data_size);
         }
 
         // 计算总数据量
         size_t total_data_size = stream_len + rect_data_size + 4;
 
         // 分配临时缓冲区来存储完整数据
         std::vector<uint8_t> total_buffer(total_data_size);
         
         // 复制图像数据
         memcpy(total_buffer.data(), stream, stream_len);
         
         // 添加矩形框数量
         uint32_t rect_count = rects.size();
         memcpy(total_buffer.data() + stream_len, &rect_count, sizeof(uint32_t));
         
         // 添加矩形框数据
         if (rect_data_size > 0) {
             memcpy(total_buffer.data() + stream_len + 4, rect_buffer.data(), rect_data_size);
         }
 
         uint32_t N_packages = total_data_size / send_size + (total_data_size % send_size == 0 ? 0 : 1);
 
         for (uint16_t i = 0; i < N_packages; i++)
         {
             int current_send_size = ((i == N_packages - 1) ? (total_data_size - i * send_size) : send_size);
             
             // 更新包头格式：使用2字节存储包序号
             send_buffer_[0] = 0xeb;
             send_buffer_[1] = 0x90;
             send_buffer_[2] = i & 0xff;         // 包序号低8位
             send_buffer_[3] = (i >> 8) & 0xff;  // 包序号高8位
             send_buffer_[4] = N_packages & 0xff;
             send_buffer_[5] = (N_packages >> 8) & 0xff;
             send_buffer_[6] = current_send_size & 0xff;
             send_buffer_[7] = (current_send_size >> 8) & 0xff;
             send_buffer_[8] = total_data_size & 0xff;
             send_buffer_[9] = (total_data_size >> 8) & 0xff;
             send_buffer_[10] = (total_data_size >> 16) & 0xff;
             send_buffer_[11] = (total_data_size >> 24) & 0xff;
             send_buffer_[12] = uav_id; // UAV ID
             send_buffer_[13] = 0x00; // 保留字节
             
             // 数据从第14字节开始
             memcpy(send_buffer_ + 14, total_buffer.data() + i * send_size, current_send_size);
             
             // 包尾
             send_buffer_[current_send_size + 14] = 0xcd;
             send_buffer_[current_send_size + 15] = 0xde;
             
             // 发送缓冲区
             udp_send_->send_buffer(reinterpret_cast<char *>(send_buffer_), current_send_size + 16);
 
         }
 
         return result;
     }
 }
 