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
#include "transmit_to_location.h"

namespace GryFlux
{
std::shared_ptr<DataObject> TransmitToLocation::process(const std::vector<std::shared_ptr<DataObject>> &inputs)
{
    auto result = std::dynamic_pointer_cast<DataPackageLandStation>(inputs[0]);
    if(!result)
    {
        LOG.error("DataPackage to DataPackageLandStation error");
    }
    // 创建数据包
    result->set_jpeg_quality(jpeg_quality_);
    result->encoder_stream();
    result->encoder_stream_to_location();
    const uint8_t *stream = result->get_location_stream();
    const size_t stream_len = result->get_location_stream_length();
    zero_mq_send_->publish((uint8_t *)stream, stream_len);
    LOG.debug("push data to location module, size: {%d}", stream_len);
    return inputs[0];
}
}