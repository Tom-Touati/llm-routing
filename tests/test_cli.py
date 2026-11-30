from llm_router.serve.cli import Terminal


def test_stray_terminal_bytes_are_removed_from_questions():
    """A stray ESC from the terminal must not eat or prefix the question ('how much' was shown as 'ow much')."""
    assert Terminal.clean("\x1bhow much is 2+2") == "how much is 2+2"
    assert Terminal.clean("\x1b[I\x1b[Oyo") == "yo"                     # focus-in / focus-out reports
    assert Terminal.clean("\x1b]11;rgb:0000/0000/0000\x07i love toast") == "i love toast"
    assert Terminal.clean("  What's the capital of Canada?\r") == "What's the capital of Canada?"
    assert Terminal.clean("Order me pizza") == "Order me pizza"
