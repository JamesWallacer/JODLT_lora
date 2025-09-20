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
#include <iostream>
#include "framework/processing_task.h"
#include "common/package_land_station.h"
#include "utils/logger.h"
#include "utils/zero_mq_client.h"
#include "utils/tools.h"

namespace GryFlux
{
    class TransmitToLocation : public ProcessingTask
    {
    public:
        TransmitToLocation(std::string &ipc_path, std::string topic, int jpeg_quality)
        {
            jpeg_quality_ = jpeg_quality;
            std::string endpoint = "ipc://" + ipc_path;
            check_path(ipc_path);
            zero_mq_send_ = new ZeroMqPublisher(endpoint, topic);
        };
        ~TransmitToLocation() { delete zero_mq_send_; };
        std::shared_ptr<DataObject> process(const std::vector<std::shared_ptr<DataObject>> &inputs) override;

    private:
        int jpeg_quality_ = 50;
        ZeroMqPublisher *zero_mq_send_ = nullptr;
    };
}
