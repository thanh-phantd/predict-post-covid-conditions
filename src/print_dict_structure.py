# Support function to view high-level structure of a dictionary
import pandas as pd
def print_dict_structure(d, max_level=None, current_level=1, indent=0):
    """
    Print the structure of a nested dictionary.

    Parameters
    ----------
    d : dict
        Nested dictionary to inspect.
    max_level : int or None, default=None
        Maximum dictionary level to display.
        If None, display all levels.
    current_level : int
        Internal recursion level.
    indent : int
        Internal indentation level.
    """

    for key, value in d.items():
        prefix = "    " * indent
        print(f"{prefix}└── {key}")

        # If value is another dictionary
        if isinstance(value, dict):

            # Stop if max_level is reached
            if max_level is not None and current_level >= max_level:

                # Count how many additional nested levels exist
                def get_max_depth(obj):
                    if not isinstance(obj, dict) or not obj:
                        return 0

                    return 1 + max(
                        get_max_depth(v)
                        for v in obj.values()
                    )

                remaining_levels = get_max_depth(value)

                if remaining_levels > 0:
                    print(
                        f"{'    ' * (indent + 1)}"
                        f"... {remaining_levels} more level(s)"
                    )

            else:
                print_dict_structure(
                    value,
                    max_level=max_level,
                    current_level=current_level + 1,
                    indent=indent + 1
                )

        # If value is a DataFrame
        elif isinstance(value, pd.DataFrame):
            columns = ", ".join(value.columns.astype(str))

            print(
                f"{'    ' * (indent + 1)}"
                f"DataFrame {value.shape} | Columns: [{columns}]"
            )

        # If value is a Series
        elif isinstance(value, pd.Series):
            print(
                f"{'    ' * (indent + 1)}"
                f"Series {value.shape}"
            )

        # Other object types
        else:
            if hasattr(value, "shape"):
                description = f"{type(value).__name__} {value.shape}"
            else:
                description = type(value).__name__

            print(
                f"{'    ' * (indent + 1)}"
                f"{description}"
            )