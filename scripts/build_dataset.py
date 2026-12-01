"""Build data/ files from ARCO-ERA5 and PARDIG-NRT (CLAUDE.md sections 3-4). Owner: T1 only.

Writes X/Y/t_{train,val,test}.npy, idx_train.npy, eval_idx.npy.
Traps: PARDIG m/h -> x1000; flip latitude to south-to-north; drop first PARDIG hour;
hourly = mean of frames at T-45, T-30, T-15, T; clip ERA5 at 75 mm/h.
"""


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
