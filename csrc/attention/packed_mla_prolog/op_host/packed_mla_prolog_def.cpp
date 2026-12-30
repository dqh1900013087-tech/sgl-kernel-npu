/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

#include "register/op_def_registry.h"
#include "sgl_operator_config.h"

#include <string_view>
#include <vector>

namespace ops
{
class SglPackedMlaProlog : public OpDef
{
public:
    explicit SglPackedMlaProlog(const char* name) : OpDef(name)
    {
        // ARCH22 supports the first column only. ARCH35 additionally supports
        // BF16/INT8, INT8/INT8 and MXFP8/MXFP8. Unused scale descriptors are BF16.
        const size_t count = std::string_view(SGL_CANN_CONFIGS[0]) == "ascend950" ? 4 : 1;
        const auto types = [count](ge::DataType t0, ge::DataType t1, ge::DataType t2, ge::DataType t3) {
            std::vector<ge::DataType> values{t0, t1, t2, t3};
            values.resize(count);
            return values;
        };
        const auto x = types(ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_FLOAT8_E4M3FN);
        const auto qb = types(ge::DT_BF16, ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT8_E4M3FN);
        const std::vector<ge::DataType> bf16(count, ge::DT_BF16);
        const std::vector<ge::DataType> index(count, ge::DT_INT64);
        const auto xScale = types(ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT8_E8M0);
        const auto qbScale = types(ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E8M0);
        const auto outScale = types(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E8M0);
        const std::vector<ge::Format> nd(count, ge::FORMAT_ND);
        const std::vector<ge::Format> nz(count, ge::FORMAT_FRACTAL_NZ);

        this->Input("token_x").ParamType(REQUIRED).DataType(x).Format(nd).UnknownShapeFormat(nd);
        this->Input("weight_dq").ParamType(REQUIRED).DataType(x).Format(nz).UnknownShapeFormat(nz);
        this->Input("weight_uq_qr").ParamType(REQUIRED).DataType(qb).Format(nz).UnknownShapeFormat(nz);
        this->Input("weight_uk").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Input("weight_dkv_kr").ParamType(REQUIRED).DataType(x).Format(nz).UnknownShapeFormat(nz);
        this->Input("rmsnorm_gamma_cq").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Input("rmsnorm_gamma_ckv").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Input("rope_sin").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Input("rope_cos").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Input("kv_cache").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Input("cache_index").ParamType(REQUIRED).DataType(index).Format(nd).UnknownShapeFormat(nd);
        this->Input("dequant_scale_x").ParamType(REQUIRED).DataType(xScale).Format(nd).UnknownShapeFormat(nd);
        this->Input("dequant_scale_w_dq").ParamType(REQUIRED).DataType(xScale).Format(nd).UnknownShapeFormat(nd);
        this->Input("dequant_scale_w_uq_qr").ParamType(REQUIRED).DataType(qbScale).Format(nd).UnknownShapeFormat(nd);
        this->Input("dequant_scale_w_dkv_kr").ParamType(REQUIRED).DataType(xScale).Format(nd).UnknownShapeFormat(nd);
        this->Output("kv_cache").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Output("query").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Output("query_rope").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Output("query_norm").ParamType(REQUIRED).DataType(qb).Format(nd).UnknownShapeFormat(nd);
        this->Output("dequant_scale_q_norm").ParamType(REQUIRED).DataType(outScale).Format(nd).UnknownShapeFormat(nd);
        this->Attr("rmsnorm_epsilon_cq").AttrType(REQUIRED).Float(1.0e-5f);
        this->Attr("rmsnorm_epsilon_ckv").AttrType(REQUIRED).Float(1.0e-5f);
        this->Attr("qc_qr_scale").AttrType(REQUIRED).Float(1.0f);
        this->Attr("kc_scale").AttrType(REQUIRED).Float(1.0f);
        this->Attr("page_size").AttrType(REQUIRED).Int(128);
        this->Attr("page_stride").AttrType(REQUIRED).Int(73728);
        for (const auto* config : SGL_CANN_CONFIGS) {
            this->AICore().AddConfig(config);
        }
    }
};
OP_ADD(SglPackedMlaProlog);
} // namespace ops
