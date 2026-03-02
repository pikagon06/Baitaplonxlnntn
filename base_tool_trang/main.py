"""Base gốc trắng để viết tool mới theo từng bước từ đầu vào.

Cách dùng nhanh:
1) Viết logic trong từng hàm TODO.
2) Chạy: python base_tool_trang/main.py --input "du lieu mau"
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolInput:
    """Định nghĩa dữ liệu đầu vào của tool."""

    raw_text: str


@dataclass
class ToolOutput:
    """Định nghĩa dữ liệu đầu ra của tool."""

    result: Any
    meta: dict[str, Any]


def parse_input(raw_text: str) -> ToolInput:
    """Bước 1: Chuẩn hóa input từ người dùng (entry point)."""
    return ToolInput(raw_text=raw_text.strip())


def validate_input(data: ToolInput) -> None:
    """Bước 2: Validate input.

    Raises:
        ValueError: khi input không hợp lệ.
    """
    if not data.raw_text:
        raise ValueError("Input rỗng. Hãy truyền --input có nội dung.")


def run_step_1(data: ToolInput) -> str:
    """Bước 3: Xử lý bước 1.

    TODO: thay bằng logic riêng của bạn.
    """
    return data.raw_text.lower()


def run_step_2(step_1_output: str) -> str:
    """Bước 4: Xử lý bước 2.

    TODO: thay bằng logic riêng của bạn.
    """
    return step_1_output


def build_output(step_2_output: str) -> ToolOutput:
    """Bước 5: Đóng gói output thống nhất cho tool."""
    return ToolOutput(
        result=step_2_output,
        meta={"length": len(step_2_output)},
    )


def run_tool(raw_text: str) -> ToolOutput:
    """Pipeline tổng: input -> validate -> step_1 -> step_2 -> output."""
    data = parse_input(raw_text)
    validate_input(data)

    step_1_output = run_step_1(data)
    step_2_output = run_step_2(step_1_output)

    return build_output(step_2_output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Base tool trắng")
    parser.add_argument("--input", required=True, help="Dữ liệu đầu vào dạng text")
    args = parser.parse_args()

    output = run_tool(args.input)
    print("Result:", output.result)
    print("Meta:", output.meta)


if __name__ == "__main__":
    main()
