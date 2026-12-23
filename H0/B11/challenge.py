from evaluate import main

EXTRA = {'large':(1840000,2048),'disk':(1850000,96)}
CONTROLS = ('single','budget','exact','65001')

if __name__=='__main__':
    main(EXTRA,CONTROLS,'extra_')
