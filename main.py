import tkinter as tk
from src.ui.window import Window

# Create the chat window and run Tkinter's event loop.
# run.cmd launches this entry point to keep the window handling user input.
if __name__ == '__main__':
    root = tk.Tk()
    Window(root)
    root.mainloop()
