"""The DFC program server and the program runtime it shares with ``dfc_agent``.

A long-running process the operator starts. It holds the catalog of programs
and skill entries, lets the dashboard or the agent choose what runs next, and
drives a stream eval as an ordinary policy client when a person starts one.
It never starts an eval and never imports the control service.
"""

__version__ = "0.1.0"
