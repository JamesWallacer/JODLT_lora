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
#include "utils/zero_mq_client.h"

void ZeroMqPublisher::publish(uint8_t *data_buffer, size_t send_len)
{
    try
    {
        zmq::message_t topicMsg(topic_.size());
        memcpy(topicMsg.data(), topic_.data(), topic_.size());
        operation_->send(topicMsg, zmq::send_flags::sndmore);

        zmq::message_t message(send_len);
        memcpy(message.data(), data_buffer, send_len);
        operation_->send(message, zmq::send_flags::none);
    }
    catch (std::exception &e)
    {
        LOG.error("ZeroMqPublisher Publish客户端 #%s 异常: %s", endpoint_.c_str(), e.what());
    }
}

void ZeroMqSubscriber::addMessageHandler(MessageHandler handler, void *handler_param)
{
    if (operation_ == nullptr)
    {
        LOG.error("ZeroMqSubscriber 操作套接字为空，无法设置消息处理函数");
        return;
    }
    if (handler == nullptr)
    {
        LOG.error("ZeroMqSubscriber 消息处理函数为空，无法设置");
        return;
    }
    this->addSocket(operation_, [handler](void *param, zmq::message_t &message, std::string &topic)
                    { handler(param, message, topic); }, handler_param, topic_);
}

void ZmqPoller::addSocket(zmq::socket_t *socket, MessageHandler handler, void *handler_param, std::string &topic)
{
    Socket s;
    s.socket = socket;
    s.handler = handler;
    s.handler_param = handler_param;
    s.topic = topic;
    sockets_.push_back(s);
    LOG.debug("ZmqPoller 添加套接字到轮询器: %s", topic.c_str());
}

void ZmqPoller::start()
{
    if (running_)
    {
        LOG.error("ZmqPoller 轮询器已经在运行");
        return;
    }
    if (sockets_.empty())
    {
        LOG.error("ZmqPoller 没有可用的套接字");
        return;
    }
    running_ = true;
    poller_thread_ = std::thread(&ZmqPoller::run, this);
    LOG.debug("ZmqPoller 轮询器线程已启动");
}
void ZmqPoller::stop()
{
    if (!running_)
    {
        LOG.error("ZmqPoller 轮询器已经停止");
        return;
    }
    running_ = false;
    if (poller_thread_.joinable())
    {
        poller_thread_.join();
    }
    LOG.debug("ZmqPoller 轮询器线程已停止");
}

void ZmqPoller::run()
{
    std::vector<zmq::pollitem_t> pollitems;

    // 为每个套接字创建轮询项
    for (const auto &s : sockets_)
    {
        zmq::pollitem_t item = {static_cast<void *>(*s.socket), 0, ZMQ_POLLIN, 0};
        pollitems.push_back(item);
    }

    // 循环处理消息
    while (running_)
    {
        try
        {
            // 轮询套接字
            zmq::poll(pollitems.data(), pollitems.size(), std::chrono::milliseconds(poll_timeout_));
            // 检查每个套接字是否有消息
            for (size_t i = 0; i < pollitems.size(); ++i)
            {
                if (pollitems[i].revents & ZMQ_POLLIN)
                {
                    // 接收消息
                    zmq::message_t message;
                    auto result = sockets_[i].socket->recv(message, zmq::recv_flags::none);
                    // 调用处理函数
                    if (result)
                    {
                        // 处理消息
                        sockets_[i].handler(sockets_[i].handler_param, message, sockets_[i].topic);
                    }
                    else
                    {
                        LOG.error("ZmqPoller 接收消息失败");
                    }
                }
            }
        }
        catch (const zmq::error_t &e)
        {
            LOG.error("ZmqPoller 轮询器异常: %s", e.what());
        }
    }
}
