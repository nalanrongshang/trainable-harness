import sys
import branch_train
import sync_train

if __name__ == '__main__':
    out = sync_train.ROOT / sys.argv[1]
    out.mkdir(exist_ok=False)
    sync_train.run(out/'terminal', eps=1e-6)
    branch_train.run(out/'branch', eps=1e-6)
