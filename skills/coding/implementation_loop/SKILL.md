# Building the program

Partial credit counts and an unwritten program scores nothing. Write a first version that covers
every part as far as you know it early, then improve it.
{% if env.test_cmd %}  {{ env.test_cmd }}        run it after every change
{% endif %}Write large files in several commands, one file per command: a single reply is limited in length.
When a test fails, find the smallest input that shows the difference and fix that rule.
{% if 'git' in channels %}Commit and push each working step; work that is not on origin/main does not count.
{% endif %}
