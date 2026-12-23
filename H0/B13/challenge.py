from evaluate import main

EXTRA = {'large':(2400000,4096)}
METHODS = ('threshold','conservative','no_probe','shared','68001')

if __name__=='__main__':
    main(EXTRA,METHODS,'extra_')
