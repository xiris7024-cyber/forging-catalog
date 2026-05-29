#!/usr/bin/env python3
"""Batch extract engineering specs from forging wheel images using Claude Vision API."""

import json
import os
import sys
import base64
import time
import concurrent.futures
from pathlib import Path

import anthropic

IMAGES_DIR = Path("/Users/stone/Desktop/forging_catalog/images")
SPECS_FILE = Path("/Users/stone/Desktop/forging_catalog/specs.json")

client = anthropic.Anthropic()

PROMPT = """You are reading an engineering drawing of a forged automotive part (wheel rim/suspension component).

Extract the following information from the title block (usually upper-left or upper-right corner):

1. product_name: The part name in English (e.g. "LEFT FRONT LOWER ARM", "SPACER PLATE")
2. material: The material specification (e.g. "12L14", "40Cr", "42CrMo")
3. weight: The weight in kg as a number (e.g. 11.36)
4. pcd: The PCD (Pitch Circle Diameter) pattern if visible (e.g. "5X112", "6X100")
5. dimensions: Key dimensions if readable (e.g. "Ø200x50" or a brief summary)
6. tolerance: Tolerance specification if visible (e.g. "±0.5")

Return ONLY a JSON object with these fields. Use null for any field that cannot be read.
Example: {"product_name":"LEFT FRONT LOWER ARM","material":"12L14","weight":11.36,"pcd":"5X112","dimensions":"Ø180x45","tolerance":"±0.5"}

Do NOT include any text outside the JSON object."""


def extract_specs(code: str) -> dict:
    """Extract specs from a single product image."""
    img_path = IMAGES_DIR / f"{code}.jpg"
    if not img_path.exists():
        return None

    with open(img_path, "rb") as f:
        img_data = base64.standard_b64encode(f.read()).decode("utf-8")

    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=512,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": img_data,
                            },
                        },
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ],
        )
        text = response.content[0].text.strip()
        # Extract JSON from response
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        return json.loads(text)
    except Exception as e:
        return {"error": str(e)}


def main():
    # Load existing specs if any
    existing = {}
    if SPECS_FILE.exists():
        with open(SPECS_FILE) as f:
            existing = json.load(f)
        print(f"Loaded {len(existing)} existing specs")

    # Get all image files
    all_codes = sorted([
        p.stem for p in IMAGES_DIR.glob("*.jpg")
    ])
    print(f"Total images: {len(all_codes)}")

    # Filter to only unprocessed codes
    to_process = [c for c in all_codes if c not in existing]
    print(f"To process: {len(to_process)}")

    if not to_process:
        print("All images already processed!")
        return

    # Process in batches with threading
    processed = 0
    errors = 0
    batch_size = 20

    def process_one(code):
        return code, extract_specs(code)

    for i in range(0, len(to_process), batch_size):
        batch = to_process[i : i + batch_size]
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            results = list(executor.map(process_one, batch))

        for code, specs in results:
            if specs and "error" not in specs:
                existing[code] = specs
                processed += 1
            else:
                existing[code] = specs or {"error": "no image"}
                errors += 1

        # Save progress
        with open(SPECS_FILE, "w") as f:
            json.dump(existing, f, indent=2, ensure_ascii=False)

        total_done = processed + errors
        pct = (i + len(batch)) / len(to_process) * 100
        print(f"[{pct:.0f}%] Processed {total_done}/{len(to_process)} (ok={processed}, err={errors})")

    print(f"\nDone! Processed: {processed}, Errors: {errors}")
    print(f"Specs saved to {SPECS_FILE}")


if __name__ == "__main__":
    main()
