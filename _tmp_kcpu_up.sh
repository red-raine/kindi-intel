#!/usr/bin/env python3
import os, sys, json, time
p = os.path.abspath(sys.argv[1])
print('abs path:', p)
print('exists:', os.path.exists(p))
if os.path.exists(p):
    print('size:', os.path.getsize(p))
    with open(p,'rb') as f:
        data = f.read()
    print('head:', data[:120])
print('sys.path[0]:', sys.path[0])
print('cwd:', os.getcwd())
print('environ PATH-like tmp env:', os.environ.get('TMPDIR'), os.environ.get('TMP'), os.environ.get('TEMP'))
