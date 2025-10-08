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

#include "utils/serial_operation.h"
#include <cstring>
#include <stdexcept>
#include <sys/ioctl.h>
#include <linux/serial.h>

speed_t SerialOperation::to_baud_flag(int baudrate)
{
    switch (baudrate)
    {
    case 9600:
        return B9600;
    case 19200:
        return B19200;
    case 38400:
        return B38400;
    case 57600:
        return B57600;
    case 115200:
        return B115200;
    default:
        return B115200;
    }
}

void SerialOperation::create_port()
{
    fd_ = open(device_.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd_ < 0)
    {
        throw std::runtime_error("open serial failed: " + device_ + ", errno=" + std::to_string(errno));
    }

    termios tio;
    memset(&tio, 0, sizeof(tio));
    if (tcgetattr(fd_, &tio) != 0)
    {
        throw std::runtime_error("tcgetattr failed, errno=" + std::to_string(errno));
    }

    cfmakeraw(&tio);
    cfsetispeed(&tio, to_baud_flag(baudrate_));
    cfsetospeed(&tio, to_baud_flag(baudrate_));

    tio.c_cflag |= (CLOCAL | CREAD);
    tio.c_cflag &= ~PARENB; // 8N1
    tio.c_cflag &= ~CSTOPB;
    tio.c_cflag &= ~CSIZE;
    tio.c_cflag |= CS8;

    // 设置读取为非阻塞+短超时（适配LoRa模块缓存刷新）
    tio.c_cc[VTIME] = 1; // 0.1s
    tio.c_cc[VMIN] = 0;

    if (tcsetattr(fd_, TCSANOW, &tio) != 0)
    {
        throw std::runtime_error("tcsetattr failed, errno=" + std::to_string(errno));
    }

    // 低延迟模式，提升交互效率
    struct serial_struct serinfo;
    if (ioctl(fd_, TIOCGSERIAL, &serinfo) == 0)
    {
        serinfo.flags |= ASYNC_LOW_LATENCY;
        ioctl(fd_, TIOCSSERIAL, &serinfo);
    }

    // 保持非阻塞，便于上层控制读取循环
    int flags = fcntl(fd_, F_GETFL, 0);
    fcntl(fd_, F_SETFL, flags | O_NONBLOCK);
}

void SerialOperation::send_buffer(const char *buffer, int send_len)
{
    int total = 0;
    while (total < send_len)
    {
        ssize_t n = write(fd_, buffer + total, send_len - total);
        if (n < 0)
        {
            if (errno == EINTR)
                continue;
            throw std::runtime_error("serial write failed, errno=" + std::to_string(errno));
        }
        total += static_cast<int>(n);
    }
    // 等待发送缓冲区完全排空，避免粘包/丢包
    tcdrain(fd_);
}

int SerialOperation::read_buffer(char *buffer, int max_len)
{
    ssize_t n = read(fd_, buffer, max_len);
    if (n < 0)
    {
        if (errno == EAGAIN || errno == EWOULDBLOCK)
        {
            // 非阻塞读取，没有数据可读
            return 0;
        }
        throw std::runtime_error("serial read failed, errno=" + std::to_string(errno));
    }
    return static_cast<int>(n);
}


