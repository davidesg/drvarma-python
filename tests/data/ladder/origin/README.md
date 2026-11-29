# The C's forecast report from an origin other than the estimation end (`-O g`)

Written by the C of record (atsw-gui `engines/drvarma`, main e964abd, where
`-O` came in with #231):

```
drvarma IPC_ES_ext.pre IPC_FR_ext.pre IPC_DE_ext.pre 1 0 -forecast 6 -estwin 216 -O -1  -o X
drvarma IPC_ES_ext.pre IPC_FR_ext.pre IPC_DE_ext.pre 1 0 -forecast 6 -estwin 216 -O 240 -o X
```

`tests/test_origin.py` asks the port for the same two and compares every
number of `X.forecast`.
