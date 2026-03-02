from __future__ import annotations

import argparse
from typing import Any, Dict

from pipeline import Pipeline


# ====== THAY THẾ CÁC HÀM NÀY KHI LÀM TOOL MỚI ======
def step_parse_input(context: Dict[str, Any]) -> Dict[str, Any]:
    """Bước 1: Chuẩn hóa input ban đầu."""
    raw_input = context.get("raw_input", "")
    context["parsed_input"] = raw_input.strip()
    return context


def step_process(context: Dict[str, Any]) -> Dict[str, Any]:
    """Bước 2: Xử lý nghiệp vụ chính (placeholder)."""
    parsed = context.get("parsed_input", "")
    context["result"] = f"TODO: xử lý dữ liệu cho tool mới từ input = '{parsed}'"
    return context


def step_output(context: Dict[str, Any]) -> Dict[str, Any]:
    """Bước 3: Trả output cuối."""
    print("Kết quả:", context.get("result"))
    return context


# ====== KẾT NỐI PIPELINE ======
def build_pipeline() -> Pipeline:
    pipeline = Pipeline()
    pipeline.add_step("Parse input", step_parse_input)
    pipeline.add_step("Business process", step_process)
    pipeline.add_step("Output", step_output)
    return pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Base gốc trắng cho tool mới")
    parser.add_argument("input", help="Input đầu vào")
    args = parser.parse_args()

    pipeline = build_pipeline()
    pipeline.run({"raw_input": args.input})


if __name__ == "__main__":
    main()
