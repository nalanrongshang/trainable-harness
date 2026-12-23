from feedback import Feedback, Model
from trials import batch, CONDITIONS

if __name__ == '__main__':
    scorer = Model()
    print('Temporary artifact test with simulated faults. Confirmed ZIPs out of 96.')
    print('scenario     static   B08')
    for condition in CONDITIONS:
        passed = []
        for mode in ('static', '58001'):
            passed.append(sum(batch(seed, condition, Feedback(mode), scorer, True)[0]['passed']
                              for seed in range(990120, 990124)))
        print(f'{condition:12} {passed[0]:5} {passed[1]:5}', flush=True)
