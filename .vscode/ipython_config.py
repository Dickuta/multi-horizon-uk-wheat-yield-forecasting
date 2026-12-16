"""IPython configuration for interactive development"""
c = get_config()

# Configure IPython to display nice output
c.InteractiveShell.display_formatter.plaintext = 'text/plain'

# Enable auto-indent
c.InteractiveShell.autoindent = True

# Show all output in interactive mode
c.InteractiveShell.show_traceback = True
c.InteractiveShell.rst_formatter = None

# Configure matplotlib to work in interactive mode
c.InteractiveShell.matplotlib = {
    'backend': 'Qt5Agg',
    'inline': {
        'formats': ['png'],
        'figure_formats': {'png': 96},
        'width': 80,
        'height': 60
    }
}

# Enable tab completion
c.InteractiveShell.autocall = 2
c.InteractiveShell.readline_display_match = 1

# Enable magic commands
c.InteractiveShell.extensions = ['ipython_extensions']
