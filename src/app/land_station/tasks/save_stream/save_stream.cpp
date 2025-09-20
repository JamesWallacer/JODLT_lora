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
#include <cstdint>
#include "save_stream.h"

namespace GryFlux
{
    constexpr uint32_t MAGIC_HEADER = 0xABCD1234;
    constexpr uint32_t MAGIC_FOOTER = 0xDCBA4321;

    std::shared_ptr<DataObject> SaveStream::process(const std::vector<std::shared_ptr<DataObject>> &inputs)
    {
        if (inputs.size() < 1)
            return nullptr;

        auto inputRes = std::dynamic_pointer_cast<DataPackage>(inputs[0]);

        // 默认输出结果向第一个输入对齐
        auto result = std::dynamic_pointer_cast<DataPackage>(inputs[0]);

        if (!inputRes)
        {
            return nullptr;
        }
        if (enable_save_)
        {

            // 获取字节流
            const uint8_t *stream_data = inputRes->get_stream();
            const size_t stream_length = inputRes->get_stream_length();

            // 确保有数据
            if (stream_data && stream_length > 0)
            {
                if (output_file_.is_open())
                {
                    output_file_.write(reinterpret_cast<const char *>(&MAGIC_HEADER), sizeof(MAGIC_HEADER));
                    output_file_.write(reinterpret_cast<const char *>(stream_data), stream_length);
                    output_file_.write(reinterpret_cast<const char *>(&MAGIC_FOOTER), sizeof(MAGIC_FOOTER));
                    output_file_.flush();
                }
            }
        }
        return result;
    }
}
