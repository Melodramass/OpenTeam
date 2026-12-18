"""Team channels shared by every scenario: board, knowledge, git workspace, sandboxed shell and skills.

Messages stay on the runtime's send_message / wait_for_message tools; everything else a team
shares lives here, held once in the scenario process and read back by agents through commands
or a read-only view mounted in their sandbox.
"""
