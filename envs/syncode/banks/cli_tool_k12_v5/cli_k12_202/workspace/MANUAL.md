# tabkit manual

tabkit reads comma-separated rows from stdin and writes rows to stdout.

    tabkit [--sep C] [--ignore-case] COMMAND [options]

Global options (before COMMAND):
  --sep C          field separator, a single character (default ,)
  --ignore-case    compare text case-insensitively

Columns are numbered from 1 to 1000. Numbers are integers or decimals like -3 or 2.50.
On an error tabkit prints a message to stderr, prints nothing to stdout and exits non-zero.

Input rules shared by every command (not spelled out here): how comment lines, double-quoted
fields, a header line, blank lines and spaces around fields are read, what a missing column
means, how errors and numbers are printed. Every command follows the same rules, so a rule
found with one command holds for all of them, and a command's output can only be predicted
once these rules are known.

Commands:
  count [--by N]                     count rows; with --by N, count rows per value of column N
  cut --fields LIST                  print the listed columns, e.g. 1,3 or 2-4
  dedup [--key N]                    remove duplicate rows (or rows with a duplicate column N)
  explode --key N [--on C]           split column N on character C into one row per part
  filter --key N (--eq V | --gt V)   keep rows whose column N equals V or is greater than V
  fmt                                print the rows as aligned columns
  head [-n K]                        print the first K rows
  join FILE --key N                  join stdin with FILE (the output of sort) on column N
  sort --key N [--num] [--rev]       sort rows by column N; --num compares numbers; --rev descending
  stats --key N                      print count, min, max and mean of the numbers in column N
  sum --key N                        sum the numbers in column N
  top --key N [-n K]                 print the K rows with the largest numbers in column N
