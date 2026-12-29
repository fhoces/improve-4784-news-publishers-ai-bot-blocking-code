"""Read the list of GenAI user agents from Table WA.5 of the paper's PDF, at run time.

The list is never typed into our code: it is read from the column "User agent" of the table.
"""
import sys

import fitz  # PyMuPDF


def read_agents(pdf_path):
    doc = fitz.open(pdf_path)
    for page in doc:
        if "Table WA.5" not in page.get_text():
            continue
        words = page.get_text("words")  # x0, y0, x1, y1, text, block, line, word
        heads = {w[4]: w for w in words if w[4] in ("User", "Description")}
        if "User" not in heads or "Description" not in heads:
            continue
        x_lo, x_hi, y_top = heads["User"][0] - 2, heads["Description"][0] - 2, heads["User"][3]
        col = [w for w in words if x_lo <= w[0] < x_hi and w[1] > y_top]
        col.sort(key=lambda w: (round(w[1]), w[0]))
        agents, carry = [], ""
        for w in col:
            token = carry + w[4]
            if token.endswith("-"):  # a name broken over two lines
                carry = token
                continue
            carry = ""
            agents.append(token.lower())
        if carry:
            agents.append(carry.lower())
        if agents:
            return agents
    raise SystemExit(f"Table WA.5 with a 'User agent' column not found in {pdf_path}")


if __name__ == "__main__":
    print("\n".join(read_agents(sys.argv[1])))
