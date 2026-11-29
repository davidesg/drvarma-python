# fuf's FORECAST REPORT as the C writes it in the ladder's `.out`

The blocks from `FORECAST REPORT:` up to the evaluation, trailing blanks
removed, of the C of record (atsw-gui `engines/drvarma`, main e964abd):

```
end.txt   IPC_ES_ext IPC_FR_ext IPC_DE_ext 1 0 -forecast 6 -estwin 216 -O -1
g240.txt  IPC_ES_ext IPC_FR_ext IPC_DE_ext 1 0 -forecast 6 -estwin 216 -O 240
ann.txt   MUSKRAT_m03 MINK_m02 1 0 -forecast 4
```

`tests/test_fuf_report.py` compares the port's `.out` with them, line by line.
