#include <netinet/ether.h>
#include <cstring>
#include <algorithm>

#include "UDPReassembler.h"
#include "utils/eth_pcap.h"

const ImageSize &get_image_size(uint8_t image_type)
{
    if (image_type == 0x00)
    {
        return IMAGE_SIZES[0]; // 640x512
    }
    else if (image_type == 0x01)
    {
        return IMAGE_SIZES[1]; // 1920x1080
    }
    else if (image_type == 0x02)
    {
        return IMAGE_SIZES[2]; // 1024x768
    }
    throw std::invalid_argument("Invalid image type");
}

UDPReassembler::UDPReassembler() {}

UDPReassembler::~UDPReassembler() {}

void UDPReassembler::processPacket(const struct pcap_pkthdr *header, const uint8_t *packet)
{
    const struct ether_header *eth_hdr = (struct ether_header *)packet;
    if (ntohs(eth_hdr->ether_type) != ETHERTYPE_IP)
    {
        LOG.error("[UDPReassembler] Not an IPv4 packet");
        return; // 不是 IPv4 数据包
    }

    const struct ip *ip_hdr = (struct ip *)(packet + sizeof(struct ether_header));
    uint16_t ip_total_len = ntohs(ip_hdr->ip_len);
    uint16_t ip_hdr_len = ip_hdr->ip_hl * 4; // IP 头部长度（以4字节为单位）
    uint16_t frag_offset = ntohs(ip_hdr->ip_off) & IP_OFFMASK;
    bool more_fragments = ntohs(ip_hdr->ip_off) & IP_MF;

    uint16_t ip_id = ntohs(ip_hdr->ip_id); // 用来标识属于同一数据包的ip分片
    uint32_t src_ip = ntohl(ip_hdr->ip_src.s_addr);
    uint32_t dst_ip = ntohl(ip_hdr->ip_dst.s_addr);

    if (ip_hdr_len + UDPHEADER > ip_total_len)
    {
        LOG.error("[UDPReassembler] Invalid IP packet");
        return; // 无效的 UDP 包
    }

    // 计算有效负载的偏移
    const uint8_t *payload = (uint8_t *)ip_hdr + ip_hdr_len;
    size_t payload_size = ip_total_len - ip_hdr_len;

    // !debug information
    // std::cout << "payload size: " << payload_size << std::endl;

    // 计算唯一 ID (src_ip, dst_ip, ip_id 组合)
    uint32_t unique_id = (src_ip ^ dst_ip) ^ ip_id;

    auto &stream = reassemblyBuffer[unique_id];
    stream.timestamp = std::chrono::steady_clock::now();

    struct FragmentInfo frag_info;
    frag_info.data = std::vector<uint8_t>(payload, payload + payload_size);
    frag_info.offset = frag_offset * 8;

    // 存储片段信息
    stream.fragments.push_back(frag_info);
    stream.total_size += payload_size;

    if (!more_fragments)
    {
        stream.last_fragment = true;
    }

    // 检查是否可以重组
    if (stream.last_fragment && stream.total_size > 0)
    {
        // 对片段按偏移排序
        std::sort(stream.fragments.begin(), stream.fragments.end(),
                  [](const FragmentInfo &a, const FragmentInfo &b)
                  { return a.offset < b.offset; });

        // 计算完整数据大小
        size_t full_size = 0;
        for (size_t i = 0; i < stream.fragments.size(); i++)
        {
            if (i == 0)
            {
                full_size += stream.fragments[i].data.size() - UDPHEADER;
            }
            else
            {
                full_size += stream.fragments[i].data.size();
            }
        }

        // ! debug infomatinon
        // std::cout << "Reassembled packet with ID: " << unique_id << " and size: " << full_size << std::endl;

        // 组装完整数据包
        std::vector<uint8_t> full_data;
        full_data.reserve(full_size);
        for (size_t i = 0; i < stream.fragments.size(); i++)
        {
            const auto &frag = stream.fragments[i];
            if (i == 0)
            {
                // 首个分片跳过 UDP 头部
                full_data.insert(full_data.end(), frag.data.begin() + UDPHEADER, frag.data.end());
            }
            else
            {
                full_data.insert(full_data.end(), frag.data.begin(), frag.data.end());
            }
        }

        packet_queue_->push(std::move(full_data));

        // 移除已完成的 UDP 数据包
        reassemblyBuffer.erase(unique_id);
    }

    cleanupExpiredFragments();
}

bool UDPReassembler::getReassembledPacket(ReassembledPacket &packet)
{
    std::lock_guard<std::mutex> lock(queueMutex);
    if (reassembledQueue.empty())
    {
        return false;
    }

    packet = std::move(reassembledQueue.front());
    reassembledQueue.pop();
    return true;
}

void UDPReassembler::cleanupExpiredFragments()
{
    auto now = std::chrono::steady_clock::now();
    for (auto it = reassemblyBuffer.begin(); it != reassemblyBuffer.end();)
    {
        if (std::chrono::duration_cast<std::chrono::seconds>(now - it->second.timestamp).count() > FRAGMENT_TIMEOUT)
        {
            it = reassemblyBuffer.erase(it);
        }
        else
        {
            ++it;
        }
    }
}
