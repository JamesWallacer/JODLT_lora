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
#include "utils/udp_operation.h"

void UDPOperation::create_server()
{
    sock_ = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock_ < 0) {
        perror("socket creation failed");
        exit(EXIT_FAILURE);
    }
    // 设置目标地址信息
    memset(&server_addr_, 0, sizeof(server_addr_));
    server_addr_.sin_family = AF_INET;
    server_addr_.sin_port = htons(port_);  // 目标端口
    server_addr_.sin_addr.s_addr = inet_addr(host_.c_str());  // 目标IP地址 
}

void UDPOperation::send_buffer(const char* buffer, int send_len)
{
    ssize_t sent_bytes = sendto(sock_, buffer, send_len, 0,
                               (struct sockaddr*)&server_addr_, sizeof(server_addr_));
    if (sent_bytes < 0) {
        perror("sendto failed");
        close(sock_);
        exit(EXIT_FAILURE);
    }
}
