try:
    from .class_session import start_class
    from .enrollment import enroll_student
    from .database import load_students, delete_student
    from .professor import enroll_professor
except ImportError:
    from class_session import start_class
    from enrollment import enroll_student
    from database import load_students, delete_student
    from professor import enroll_professor


def delete_student_menu():
    roll_no = input("Enter roll number to delete: ").strip()

    if delete_student(roll_no):
        print("Student deleted.")
    else:
        print("Student not found.")


def show_students():
    students = load_students()

    print()
    print("========== STUDENTS ==========")

    if len(students) == 0:
        print("No students enrolled.")
    else:
        for roll_no in students:
            name = students[roll_no]["name"]
            department = students[roll_no]["department"]

            print("Roll:", roll_no, "| Name:", name, "| Department:", department)

    print("==============================")
    print()


def main():
    while True:
        print()
        print("===== PrivateAttend =====")
        print()

        print("1. Enroll Student")
        print("2. Start Class")
        print("3. Show Students")
        print("4. Delete Student")
        print("5. Enroll Professor")
        print("6. Exit")

        choice = input("Enter your choice: ").strip()

        if choice == "1":
            enroll_student()

        elif choice == "2":
            start_class()

        elif choice == "3":
            show_students()

        elif choice == "4":
            delete_student_menu()

        elif choice == "5":
            enroll_professor()

        elif choice == "6":
            print("Exiting...")
            break

        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()