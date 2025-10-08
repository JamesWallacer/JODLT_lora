#include "land_stream_center.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <sstream>
#include <iomanip>

#include <sys/select.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

namespace GryFlux
{
    // 简单十六进制转储（调试用）
    static std::string hex_dump(const uint8_t* data, size_t len) {
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (size_t i = 0; i < len; ++i) {
            oss << std::setw(2) << static_cast<unsigned>(data[i]) << " ";
        }
        return oss.str();
    }

    // ========== 帧管理 ==========

    void LandStreamCenter::begin_new_frame(uint32_t stream_len, uint16_t total_packets)
    {
        current_stream_len_    = stream_len;
        current_total_packets_ = total_packets;
        received_packets_.assign(current_total_packets_, false);
        received_count_ = 0;
        frame_buffer_.assign(current_stream_len_, 0); // 每帧独立缓冲，避免旧帧残留
        frame_active_ = true;
        last_tail_seen_ts_ = {};
        LOG.info("[LandStreamCenter] Begin new frame: len=%u total=%u", current_stream_len_, current_total_packets_);
    }

    void LandStreamCenter::finalize_frame(bool timeout_or_incomplete, size_t &lost_packet_count)
    {
        if (!frame_active_) return;

        size_t missing = (received_count_ < current_total_packets_)
                         ? (current_total_packets_ - received_count_) : 0;

        if (missing > 0 && timeout_or_incomplete) {
            lost_packet_count += missing; // 累计真实缺分片数（不双计）
            LOG.debug("[LandStreamCenter] Incomplete frame: received=%u/%u missing=%zu",
                     received_count_, current_total_packets_, missing);
        }

        // // 保存原始码流（使用每帧缓冲）
        // static int raw_save_count = 0;
        // std::string raw_save_path = "raw_stream_" + std::to_string(raw_save_count++) + ".bin";
        // if (FILE* raw_fp = fopen(raw_save_path.c_str(), "wb")) {
        //     fwrite(frame_buffer_.data(), 1, current_stream_len_, raw_fp);
        //     fclose(raw_fp);
        //     LOG.info("[LandStreamCenter] Saved raw stream to %s (missing=%zu)", raw_save_path.c_str(), missing);
        // } else {
        //     LOG.error("[LandStreamCenter] Failed to save raw stream to %s", raw_save_path.c_str());
        // }

        // 解析并投递
        auto input_data = std::make_shared<DataPackageLandStation>();
        input_data->set_stream(reinterpret_cast<uint8_t*>(frame_buffer_.data()), current_stream_len_);
        input_data->parse_stream();

        if (!addData(input_data)) {
            LOG.error("[LandStreamCenter] Failed to add input data to pipeline");
        } else {
            frame_count_++;
            LOG.debug("[LandStreamCenter] Frame %d produced", frame_count_);
        }

        // 重置
        frame_active_ = false;
        received_packets_.clear();
        frame_buffer_.clear();
        current_stream_len_ = 0;
        current_total_packets_ = 0;
        received_count_ = 0;
        last_tail_seen_ts_ = {};
    }

    // ========== 主线程（消费者） ==========

    void LandStreamCenter::run()
    {
        LOG.info("[LandStreamCenter] Producer start");

        size_t lost_packet_count = 0;
        size_t total_received_bytes = 0;

        // 启动串口数据读取线程（不再 detach，以便 join）
        reader_thread_ = std::thread([this]() { read_serial_data(); });

        // —— 启动速度打印侧线程（新增）——
        speed_thread_running_.store(true);
        speed_thread_ = std::thread([this]() {
            using namespace std::chrono;
            auto last_ts = steady_clock::now();
            uint64_t last_raw = 0, last_payload = 0;

            while (running.load() && speed_thread_running_.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(SPEED_LOG_INTERVAL_MS));

                auto now        = steady_clock::now();
                auto elapsed_ms = duration_cast<milliseconds>(now - last_ts).count();
                if (elapsed_ms <= 0) continue;

                uint64_t cur_raw     = total_raw_bytes_.load(std::memory_order_relaxed);
                uint64_t cur_payload = total_payload_bytes_.load(std::memory_order_relaxed);
                uint64_t d_raw       = cur_raw     - last_raw;
                uint64_t d_payload   = cur_payload - last_payload;

                double secs          = static_cast<double>(elapsed_ms) / 1000.0;
                double raw_kBps      = d_raw     / secs / 1024.0;
                double payload_kBps  = d_payload / secs / 1024.0;

                LOG.info("[LandStreamCenter] 当前接收速度: payload=%.2f KB/s, raw=%.2f KB/s",
                        payload_kBps, raw_kBps);

                last_ts      = now;
                last_raw     = cur_raw;
                last_payload = cur_payload;
            }
        });


        // 速度统计初始化（新增）
        speed_last_ts_ = std::chrono::steady_clock::now();
        speed_last_raw_bytes_ = 0;
        speed_last_payload_bytes_ = 0;

        auto maybe_log_speed = [this]() {
            auto now_speed  = std::chrono::steady_clock::now();
            auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now_speed - speed_last_ts_).count();
            if (elapsed_ms >= SPEED_LOG_INTERVAL_MS) {
                uint64_t cur_raw     = total_raw_bytes_.load(std::memory_order_relaxed);
                uint64_t cur_payload = total_payload_bytes_.load(std::memory_order_relaxed);
                uint64_t delta_raw     = cur_raw     - speed_last_raw_bytes_;
                uint64_t delta_payload = cur_payload - speed_last_payload_bytes_;
                double secs = (elapsed_ms > 0) ? (static_cast<double>(elapsed_ms) / 1000.0) : 1.0;
                double raw_kBps     = delta_raw     / secs / 1024.0;
                double payload_kBps = delta_payload / secs / 1024.0;
                LOG.info("[LandStreamCenter] 当前接收速度: payload=%.2f KB/s, raw=%.2f KB/s",
                        payload_kBps, raw_kBps);
                speed_last_ts_            = now_speed;
                speed_last_raw_bytes_     = cur_raw;
                speed_last_payload_bytes_ = cur_payload;
            }
        };

        while (running.load())
        {
            std::shared_ptr<uint8_t> shared_buffer;
            packet_queue_->wait_and_pop(shared_buffer);

            maybe_log_speed();

            // 空指针哨兵：读线程结束或 stop() 时推入
            if (!shared_buffer) {
                LOG.info("[LandStreamCenter] Sentinel received, exiting run loop.");
                break;
            }
            // if (!shared_buffer) {
            //     LOG.info("[LandStreamCenter] Sentinel received.");
            //     if (frame_active_) {
            //         LOG.debug("[LandStreamCenter] Forcing finalize of active frame on sentinel.");
            //         finalize_frame(/*timeout_or_incomplete=*/true, /*lost_packet_count=*/lost_packet_count);
            //     }
            //     break;
            // }

            uint8_t *buffer = shared_buffer.get();

            try
            {
                if (!(buffer[0] == 0xEB && buffer[1] == 0x90)) {
                    LOG.error("Invalid packet header, skipping...");
                    continue;
                }

                // // 结束包
                // if (buffer[2] == 0xFF) {
                //     LOG.info("[LandStreamCenter] End of stream detected (in main thread).");
                //     break;
                // }
                

                // 控制包：将 0xFF 视为“帧分隔符”，不退出

                if (buffer[2] == 0xFF)
                {
                    if (frame_active_) {
                        LOG.info("[LandStreamCenter] Frame delimiter (0xFF) received; finalize current frame.");
                        // 不计缺片收尾（若你希望严格计缺片，改为 true）
                        finalize_frame(/*timeout_or_incomplete=*/false, /*lost_packet_count=*/lost_packet_count);
                    } else {
                        // 常见：最后一片已到并收尾后，控制包才到；直接忽略
                        LOG.debug("[LandStreamCenter] Delimiter 0xFF received but no active frame; ignored.");
                    }
                    continue; // 继续收后续帧
                }
                
                // // —— 先解析出关键字段（为判断 0xFF 真·结束做准备）——
                // uint16_t packet_id     = static_cast<uint16_t>(buffer[3] | (buffer[4] << 8));
                // uint16_t packet_size   = static_cast<uint16_t>(buffer[5] | (buffer[6] << 8));
                // uint32_t stream_len    = (static_cast<uint32_t>(buffer[7]) |
                //                         (static_cast<uint32_t>(buffer[8])  << 8) |
                //                         (static_cast<uint32_t>(buffer[9])  << 16)|
                //                         (static_cast<uint32_t>(buffer[10]) << 24));
                // uint16_t total_packets = static_cast<uint16_t>(buffer[11] | (buffer[12] << 8));
                // // —— 方案 C：0xFE = 帧分隔；0xFF（字段全 0）= 真·结束 —— //
                // if (buffer[2] == 0xFE) {
                //     if (frame_active_) {
                //         LOG.info("[LandStreamCenter] Frame delimiter (0xFE) received; finalize current frame.");
                //         finalize_frame(/*timeout_or_incomplete=*/false, lost_packet_count);
                //     } else {
                //         LOG.debug("[LandStreamCenter] 0xFE received but no active frame; ignored.");
                //     }
                //     continue; // 继续收下一帧
                // }
                // if (buffer[2] == 0xFF) {
                //     if (packet_id == 0 && packet_size == 0 && stream_len == 0 && total_packets == 0) {
                //         LOG.info("[LandStreamCenter] End-of-stream (0xFF) with all-zero fields; stopping.");
                //         break; // 真·结束
                //     } else {
                //         // 兼容异常：非零字段的 0xFF，当作分隔符处理更安全
                //         if (frame_active_) {
                //             LOG.debug("[LandStreamCenter] Non-zero 0xFF control packet; treating as delimiter.");
                //             finalize_frame(false, lost_packet_count);
                //         } else {
                //             LOG.debug("[LandStreamCenter] Non-zero 0xFF with no active frame; ignored.");
                //         }
                //         continue;
                //     }
                // }

                // 按发送协议解析
                uint16_t packet_id     = static_cast<uint16_t>(buffer[3] | (buffer[4] << 8));  // LE16
                uint16_t packet_size   = static_cast<uint16_t>(buffer[5] | (buffer[6] << 8));  // LE16
                uint32_t stream_len    = (static_cast<uint32_t>(buffer[7]) |
                                         (static_cast<uint32_t>(buffer[8])  << 8) |
                                         (static_cast<uint32_t>(buffer[9])  << 16)|
                                         (static_cast<uint32_t>(buffer[10]) << 24));        // LE32
                uint16_t total_packets = static_cast<uint16_t>(buffer[11] | (buffer[12] << 8)); // LE16

                // LOG.debug("[LandStreamCenter] Packet ID=%u Size=%u StreamLen=%u Total=%u",
                //           packet_id, packet_size, stream_len, total_packets);

                // 帧初始化/切换
                if (!frame_active_) {
                    begin_new_frame(stream_len, total_packets);
                } else if (stream_len != current_stream_len_ || total_packets != current_total_packets_) {
                    // 新帧开始但旧帧未齐：按策略结束旧帧
                    finalize_frame(/*timeout*/true, lost_packet_count);
                    begin_new_frame(stream_len, total_packets);
                }

                // 边界检查（先于索引）
                if (packet_id >= current_total_packets_) {
                    LOG.error("Invalid packet_id=%u (>= total=%u)", packet_id, current_total_packets_);
                    continue;
                }
                if (packet_size > LORA_MAX_PAYLOAD) {
                    LOG.error("packet_size=%u exceeds LORA_MAX_PAYLOAD=%d", packet_size, LORA_MAX_PAYLOAD);
                    continue;
                }
                size_t offset = static_cast<size_t>(packet_id) * LORA_MAX_PAYLOAD;
                if (offset + packet_size > frame_buffer_.size()) {
                    LOG.error("Frame buffer overflow: off=%zu size=%u cap=%zu", offset, packet_size, frame_buffer_.size());
                    continue;
                }

                // 拷贝负载（第13字节起）
                if (!received_packets_[packet_id]) {
                    std::memcpy(frame_buffer_.data() + offset, buffer + 13, packet_size);
                    received_packets_[packet_id] = true;
                    received_count_++;
                    total_received_bytes += packet_size;

                    total_payload_bytes_.fetch_add(static_cast<uint64_t>(packet_size), std::memory_order_relaxed);


                    // LOG.debug("Packet %u payload[0..15]: %s",
                    //           packet_id, hex_dump(buffer + 13, std::min<size_t>(packet_size, 16)).c_str());
                }

                // 记录“最后分片”到达，后续进入宽限窗口
                auto now = std::chrono::steady_clock::now();
                if (packet_id == current_total_packets_ - 1) {
                    last_tail_seen_ts_ = now;
                }

                // 尝试完成
                if (received_count_ == current_total_packets_) {
                    finalize_frame(/*timeout_or_incomplete*/false, lost_packet_count);
                } else if (last_tail_seen_ts_.time_since_epoch().count() != 0) {
                    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_tail_seen_ts_).count();
                    if (ms >= GRACE_WINDOW_MS) {
                        finalize_frame(/*timeout_or_incomplete*/true, lost_packet_count);
                    }
                }

                // 速度统计与日志（新增）
                {
                    auto now_speed   = std::chrono::steady_clock::now();
                    auto elapsed_ms  = std::chrono::duration_cast<std::chrono::milliseconds>(now_speed - speed_last_ts_).count();
                    if (elapsed_ms >= SPEED_LOG_INTERVAL_MS) {
                        uint64_t cur_raw     = total_raw_bytes_.load(std::memory_order_relaxed);
                        uint64_t cur_payload = total_payload_bytes_.load(std::memory_order_relaxed);
                        uint64_t delta_raw     = cur_raw     - speed_last_raw_bytes_;
                        uint64_t delta_payload = cur_payload - speed_last_payload_bytes_;
                        double secs = (elapsed_ms > 0) ? (static_cast<double>(elapsed_ms) / 1000.0) : 1.0;
                        double raw_kBps     = delta_raw     / secs / 1024.0;
                        double payload_kBps = delta_payload / secs / 1024.0;
                        LOG.info("[LandStreamCenter] 当前接收速度: payload=%.2f KB/s, raw=%.2f KB/s",
                                payload_kBps, raw_kBps);
                        speed_last_ts_            = now_speed;
                        speed_last_raw_bytes_     = cur_raw;
                        speed_last_payload_bytes_ = cur_payload;
                    }
                }
            }
            catch (const std::exception &e)
            {
                LOG.error("Error processing packet: %s", e.what());
            }
        }

        // 结束：通知读线程并等待其退出
        running.store(false);
        packet_queue_->push(std::shared_ptr<uint8_t>()); // 再推一次哨兵，幂等

        if (reader_thread_.joinable()) {
            reader_thread_.join();
        }

        // —— 回收速度打印侧线程（新增）——
        speed_thread_running_.store(false);
        if (speed_thread_.joinable()) {
            speed_thread_.join();
        }

        this->stop();
        LOG.info("[LandStreamCenter] Producer finished, generated %d frames", frame_count_);
        LOG.info("[LandStreamCenter] Total received bytes: %zu", total_received_bytes);
        LOG.info("[LandStreamCenter] Total lost packets (by frame shortfall): %zu", lost_packet_count);
    }

    // ========== 读线程（生产者） ==========

    void LandStreamCenter::read_serial_data()
    {
        LOG.info("[LandStreamCenter] Serial data reading thread started");

        std::vector<uint8_t> stream_buffer;
        stream_buffer.reserve(64 * 1024);

        const uint8_t HEAD0 = 0xEB, HEAD1 = 0x90, TAIL0 = 0xCD, TAIL1 = 0xDE;

        while (running.load())
        {
            int fd = serial_->get_fd();
            if (fd < 0) break;

            fd_set rfds;
            FD_ZERO(&rfds);
            FD_SET(fd, &rfds);
            struct timeval tv; tv.tv_sec = 0; tv.tv_usec = 50 * 1000; // 50ms

            int ret = select(fd + 1, &rfds, nullptr, nullptr, &tv);
            if (ret < 0)
            {
                LOG.error("[LandStreamCenter] select() error, errno=%d", errno);
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                continue;
            }

            if (ret > 0 && FD_ISSET(fd, &rfds))
            {
                uint8_t buf[4096];
                int n = serial_->read_buffer(reinterpret_cast<char *>(buf), sizeof(buf));
                if (n > 0)
                {
                    // 控制缓冲增长：超 1MB 时，尽量裁到最近包头
                    if (stream_buffer.size() + static_cast<size_t>(n) > (1u << 20))
                    {
                        size_t pos = 0; bool found = false;
                        for (; pos + 1 < stream_buffer.size(); ++pos) {
                            if (stream_buffer[pos] == HEAD0 && stream_buffer[pos+1] == HEAD1) { found = true; break; }
                        }
                        if (found) {
                            stream_buffer.erase(stream_buffer.begin(), stream_buffer.begin() + pos);
                        } else {
                            stream_buffer.clear();
                        }
                    }
                    stream_buffer.insert(stream_buffer.end(), buf, buf + n);
                    total_raw_bytes_.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed); // （新增）
                    // LOG.info("[LandStreamCenter] read %d bytes, stream_buffer=%zu", n, stream_buffer.size());
                }
            }

            // 抽取完整包
            bool extracted = true;
            while (extracted)
            {
                extracted = false;
                // 找头
                size_t i = 0;
                while (i + 1 < stream_buffer.size())
                {
                    if (stream_buffer[i] == HEAD0 && stream_buffer[i + 1] == HEAD1) break;
                    ++i;
                }
                if (i > 0) {
                    stream_buffer.erase(stream_buffer.begin(), stream_buffer.begin() + i);
                }
                if (stream_buffer.size() < 13) break; // 不足以形成头

                // 与主线程一致：packet_size 位于 [5..6]
                const uint8_t *header = stream_buffer.data();
                uint16_t packet_size = static_cast<uint16_t>(header[5] | (header[6] << 8));
                size_t needed = 13 + static_cast<size_t>(packet_size) + 2;

                if (stream_buffer.size() < needed) break; // 还没收够

                // 校验尾
                if (stream_buffer[needed - 2] != TAIL0 || stream_buffer[needed - 1] != TAIL1)
                {
                    LOG.debug("[LandStreamCenter] tail mismatch, resync one byte");
                    stream_buffer.erase(stream_buffer.begin());
                    continue;
                }

                // 取出完整包并入队
                std::shared_ptr<uint8_t> packet(new uint8_t[needed], std::default_delete<uint8_t[]>());
                std::memcpy(packet.get(), stream_buffer.data(), needed);
                packet_queue_->push(packet);
                LOG.debug("[LandStreamCenter] packet extracted len=%zu", needed);

                // 从缓冲移除该包
                stream_buffer.erase(stream_buffer.begin(), stream_buffer.begin() + needed);
                extracted = true;
            }
        }

        LOG.info("[LandStreamCenter] Serial data reading thread finished");
        // 推哨兵，确保主线程不阻塞
        packet_queue_->push(std::shared_ptr<uint8_t>());
    }
}
