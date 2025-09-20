#pragma once

#include <iostream>
#include <map>
#include <vector>
#include <queue>
#include <mutex>
#include <chrono>
#include <netinet/ip.h>
#include <netinet/udp.h>

#include "utils/threadsafe_queue.h"
#include "utils/eth_pcap.h"

// 数据包相关常量
#define MTUSIZE 1514
#define IPHEADER 20
#define UDPHEADER 8
#define ETHHEADER 14

#define PCAPRECEIVESIZE 1472 // 包含ip头(20)，udp头(8)，以太网头(14)，数据包包头(16)，数据包包尾(4)，时间戳(9)，imu(104),图片(1024)
#define SENDSIZE 16404       // sendsize = timestamp + imu + image_data(datasize) + old)header + footer
#define DATASIZE 16384

#define PROTOCOLHEADERSIZE 42
#define HEADERSIZE 16
#define ID0HEADER 153
#define TIMESTAMPPOSITION 16
#define IMUPosition 24
#define FOOTERSIZE 4

#define WAITINGTIME 10

#define IP_HEADER_MIN_LEN 20
#define FRAGMENT_TIMEOUT 5 // 超时时间（秒）

struct ReassembledPacket
{
    std::vector<uint8_t> data;
    uint32_t src_ip;
    uint32_t dst_ip;
    uint16_t src_port;
    uint16_t dst_port;
};

// 图像分辨率的常量
struct ImageSize
{
    int width;
    int height;
    int total_packets; // 图像总共需要多少个包
};

//  0红外: 640x512
//  1电视: 1280x1080
//  2微光: 1024x768
const ImageSize IMAGE_SIZES[] = {
    {640, 512, 20},    // 640x512 0x00
    {1920, 1080, 127}, // 1920x1080 0x01
    {1024, 768, 48},   // 1024x768 0x02
};

const ImageSize &get_image_size(uint8_t image_type);

class UDPReassembler
{
public:
    UDPReassembler();
    ~UDPReassembler();

    void processPacket(const struct pcap_pkthdr *header, const uint8_t *packet);
    bool getReassembledPacket(ReassembledPacket &packet);
    void setPacketQueue(threadsafe_queue<std::vector<uint8_t>> *packet_queue) { packet_queue_ = packet_queue; }

    static void packet_handler(u_char *param, const struct pcap_pkthdr *header, const u_char *pkt_data)
    {
        UDPReassembler *reassembler = reinterpret_cast<UDPReassembler *>(param);
        reassembler->processPacket(header, pkt_data);
    }

private:
    struct FragmentInfo
    {
        std::vector<uint8_t> data;
        uint16_t offset;
    };

    struct UDPStream
    {
        std::vector<FragmentInfo> fragments;
        size_t total_size = 0;
        bool last_fragment = false;
        std::chrono::steady_clock::time_point timestamp;
    };

    std::map<uint32_t, UDPStream> reassemblyBuffer;
    std::queue<ReassembledPacket> reassembledQueue;
    std::mutex queueMutex;

    threadsafe_queue<std::vector<uint8_t>> *packet_queue_;

    void cleanupExpiredFragments();
};
