/*************************************************************************************************************************
 * Copyright 2025 fcc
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
 #include <opencv2/opencv.hpp>
 #include "framework/processing_task.h"
 #include "common/package.h"
 #include "utils/logger.h"
 #include "utils/udp_operation.h"
 namespace GryFlux
 {
     class ToVisualization : public ProcessingTask
     {
     public:
         ToVisualization(std::string &host, int &port)
         {
             udp_send_ = new UDPOperation(host, port);
             udp_send_->create_server();
         };
         ~ToVisualization() { delete udp_send_; };
         std::shared_ptr<DataObject> process(const std::vector<std::shared_ptr<DataObject>> &inputs) override;
 
     private:
         UDPOperation *udp_send_ = nullptr;
         int send_size = 1024;
         uint8_t send_buffer_[1040];
     };
 }