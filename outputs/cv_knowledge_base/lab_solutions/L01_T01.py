"""Lab 01 Task 1: Object-Oriented Grocery Manager

Run: python L01_T01.py

Approach:
1. A GroceryManager class keeps a dictionary: item name -> {'quantity', 'price'}.
2. add_item validates the input; adding an item that is already in the list adds to its quantity.
3. remove_item raises a clear KeyError when the item is not in the list (the required error handling).
4. total_cost sums quantity x unit price over all items.

Observations:
- A class keeps the data and the operations on it together, so the list cannot be changed in an invalid way
  from outside (every change goes through add_item / remove_item).
- The demo below adds items, prints the list and total, removes one, and shows the error for a missing item.
"""


class GroceryManager:
    """A grocery list with quantities and unit prices."""

    def __init__(self):
        self.items = {}                      # name -> {'quantity': int, 'price': float}

    def add_item(self, item, quantity, price):
        if not isinstance(item, str) or not item.strip():
            raise ValueError('Item name must be a non-empty string')
        if quantity <= 0:
            raise ValueError(f'Quantity must be positive, got {quantity}')
        if price < 0:
            raise ValueError(f'Price cannot be negative, got {price}')
        name = item.strip().lower()
        old = self.items.get(name, {'quantity': 0})['quantity']
        self.items[name] = {'quantity': old + quantity, 'price': float(price)}

    def remove_item(self, item):
        name = item.strip().lower()
        if name not in self.items:
            raise KeyError(f"Cannot remove '{item}': it is not in the grocery list")
        return self.items.pop(name)

    def total_cost(self):
        return sum(v['quantity'] * v['price'] for v in self.items.values())

    def show(self):
        if not self.items:
            print('  (empty list)')
        for name, v in self.items.items():
            print(f"  {name:<10} qty {v['quantity']:>3}  x {v['price']:>6.2f} = {v['quantity'] * v['price']:>8.2f}")


if __name__ == '__main__':
    g = GroceryManager()
    g.add_item('Milk', 2, 1.50)
    g.add_item('Bread', 1, 2.25)
    g.add_item('Eggs', 12, 0.20)
    g.add_item('milk', 1, 1.50)              # same item again: quantity goes 2 -> 3
    print('Grocery list:')
    g.show()
    print(f'Total cost: {g.total_cost():.2f}')

    print('\nRemoving bread ...')
    g.remove_item('Bread')
    g.show()
    print(f'Total cost: {g.total_cost():.2f}')

    print('\nError handling:')
    try:
        g.remove_item('Chocolate')
    except KeyError as e:
        print('  KeyError:', e)
    try:
        g.add_item('Rice', -2, 3.0)
    except ValueError as e:
        print('  ValueError:', e)
