# Running the reference

Each run of `{{ env.reference_cmd }}` costs time. Make each run answer one question you wrote down first.
1. Start with rules that every part shares: no output can be predicted until they are known.
{% for hint in env.probing_hints %}   - {{ hint }}
{% endfor %}2. Then one part at a time: each documented option, then edge cases.
3. Choose inputs whose possible answers give different outputs, and change one thing at a time.
4. Always show stderr and the exit code, for example:
     {{ env.probe_example }}
5. A script that loops over many cases pays for every run inside it. Run only what you need.
{% if 'knowledge' in channels %}6. Record each confirmed rule with know fact right away{% if team_size > 1 %}, and know grep before running a question someone may have answered{% endif %}.
{% endif %}
