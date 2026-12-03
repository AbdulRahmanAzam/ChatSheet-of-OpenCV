"""Lab 01 Task 2: Advanced Student Record System

Run: python L01_T02.py

Approach:
1. Records are a nested dictionary: student ID -> {'Name': str, 'Major': str, 'Grades': [numbers]}.
2. top_student(records) computes each student's average grade and returns the name with the highest one
   (students with no grades are skipped; ties return every tied name).
3. search_by_major(records, major) prints every student enrolled in that major (case-insensitive).

Observations:
- The outer dictionary gives O(1) lookup by student ID; the inner dictionary keeps each student's fields named.
"""


def average(grades):
    return sum(grades) / len(grades)


def top_student(records):
    """Name(s) and value of the highest average grade."""
    averages = {sid: average(info['Grades']) for sid, info in records.items() if info['Grades']}
    if not averages:
        return [], None
    best = max(averages.values())
    names = [records[sid]['Name'] for sid, avg in averages.items() if avg == best]
    return names, best


def search_by_major(records, major):
    """Print and return the students enrolled in `major`."""
    found = {sid: info for sid, info in records.items() if info['Major'].casefold() == major.casefold()}
    print(f"Students in {major}:")
    if not found:
        print('  none')
    for sid, info in found.items():
        print(f"  {sid}: {info['Name']} (average {average(info['Grades']):.1f})" if info['Grades']
              else f"  {sid}: {info['Name']} (no grades yet)")
    return found


if __name__ == '__main__':
    students = {
        'S001': {'Name': 'Ayesha', 'Major': 'Computer Science', 'Grades': [88, 92, 79]},
        'S002': {'Name': 'Bilal', 'Major': 'Artificial Intelligence', 'Grades': [95, 90, 93]},
        'S003': {'Name': 'Hina', 'Major': 'Computer Science', 'Grades': [70, 85, 90]},
        'S004': {'Name': 'Omar', 'Major': 'Data Science', 'Grades': []},
    }
    names, best = top_student(students)
    print(f"Highest average: {', '.join(names)} with {best:.2f}\n")
    search_by_major(students, 'computer science')
    search_by_major(students, 'Physics')
