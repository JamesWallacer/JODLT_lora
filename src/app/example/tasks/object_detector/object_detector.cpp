/*************************************************************************************************************************
 * Copyright 2025 Grifcc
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

#include "object_detector.h"

namespace GryFlux
{
    std::shared_ptr<DataObject> ObjectDetector::process(const std::vector<std::shared_ptr<DataObject>> &inputs)
    {
        if (inputs.empty())
            return nullptr;

        auto input_data = std::dynamic_pointer_cast<DataPackage>(inputs[0]);
        if (!input_data || input_data->get_rgb().empty())
        {
            return nullptr;
        }

        // 随机生成一些检测结果
        for (int i = 0; i < 5; ++i)
        {
            ObjectInfo obj;
            obj.uid = i;
            obj.tracker_id = i;
            obj.rect.x = i * 50;
            obj.rect.y = i * 50;
            obj.rect.w = 100;
            obj.rect.h = 100;
            obj.prob = 0.8;
            obj.label = i % 3;
            obj.wgs84[0] = 0.0;
            obj.wgs84[1] = 0.0;
            obj.wgs84[2] = 0.0;
            input_data->push_object_info(obj);
        }
        input_data->set_obj_num(5);

        return input_data;
    }
}