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
#pragma once

#include <string>
#include <termios.h>
#include <unistd.h>
#include <fcntl.h>
#include <cerrno>

class SerialOperation
{
public:
    SerialOperation(const std::string &device, int baudrate) : device_(device), baudrate_(baudrate) {}
    ~SerialOperation()
    {
        if (fd_ >= 0)
            close(fd_);
    }

    void create_port();
    void send_buffer(const char *buffer, int send_len);
    int read_buffer(char *buffer, int max_len);
    int get_fd() const { return fd_; }

private:
    speed_t to_baud_flag(int baudrate);

private:
    std::string device_;
    int baudrate_;
    int fd_{-1};
};


