
#include "slau.h"

#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace
{
    const char *const DATA_FILE = "date.txt";
    const int MAX_N = 10000;   
    using solver_fn = int (*)(double *, double *, double *, int);

    struct method_info
    {
        const char *name;
        solver_fn solve;
    };

    const method_info METHODS[] = {
        {"Gauss (no pivot)",            gauss_no_pivot},
        {"Gauss (column pivot)",        gauss_column_pivot},
        {"Gauss (row pivot)",           gauss_row_pivot},
        {"Gauss (full pivot)",          gauss_full_pivot},
        {"Gauss (full pivot, indexed)", gauss_full_pivot_indexed},
        {"Householder reflections",     householder},
    };
    const int METHOD_COUNT = sizeof(METHODS) / sizeof(METHODS[0]);

    int read_int(const char *prompt, int lo, int hi)
    {
        int value;
        while (true)
        {
            std::printf("%s", prompt);
            if (std::cin >> value && value >= lo && value <= hi)
                return value;
            if (std::cin.eof())
            {
                std::printf("\nInput closed.\n");
                std::exit(1);
            }
            std::cin.clear();
            std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
            std::printf("Wrong input: enter an integer from %d to %d.\n", lo, hi);
        }
    }

    struct run_result
    {
        int status = SOLVE_SINGULAR;
        double seconds = 0.0;
        std::vector<double> x, r, e;           
        std::vector<double> a_after, b_after;  
    };

  
    run_result run_method(const method_info &m, const std::vector<double> &a, const std::vector<double> &b,
                          const std::vector<double> &x_exact, int n)
    {
        run_result res;
        res.a_after = a;
        res.b_after = b;
        res.x.assign(n, 0.0);

        const std::clock_t start = std::clock();
        res.status = m.solve(res.a_after.data(), res.b_after.data(), res.x.data(), n);
        res.seconds = static_cast<double>(std::clock() - start) / CLOCKS_PER_SEC;

        if (res.status == SOLVE_OK)
        {
            res.r.assign(n, 0.0);
            calc_residual(a.data(), res.x.data(), b.data(), res.r.data(), n);
            if (!x_exact.empty())
            {
                res.e.assign(n, 0.0);
                calc_error(x_exact.data(), res.x.data(), res.e.data(), n);
            }
        }
        return res;
    }

    void print_norms(const char *title, const std::vector<double> &v, int n)
    {
        std::printf("%s:\n", title);
        std::printf("  Euclid norm     : %.7e\n", euclid_norm(v.data(), n));
        std::printf("  Manhattan norm  : %.7e\n", manhattan_norm(v.data(), n));
        std::printf("  Chebyshev norm  : %.7e\n", chebyshev_norm(v.data(), n));
        std::printf("  Mean abs error  : %.7e\n", mean_abs_error(v.data(), n));
    }

    void show_single(const method_info &m, const run_result &res, int n, int size)
    {
        std::printf("\n===== %s =====\n", m.name);
        if (res.status != SOLVE_OK)
        {
            std::printf("Pivot element is zero (or too close to zero): the matrix is singular\n"
                        "or this method can't be applied to it. Try a method with pivoting.\n");
            return;
        }

        std::printf("\nMatrix after the method (upper triangular):\n");
        print_system(res.a_after.data(), res.b_after.data(), n, size);

        std::printf("\nSolution x:\n");
        print_vector(res.x.data(), n, size, "x");

        std::printf("\nResidual r = Ax - b:\n");
        print_vector(res.r.data(), n, size, "r");
        std::printf("\n");
        print_norms("Residual metrics", res.r, n);

        if (!res.e.empty())
        {
            std::printf("\nError e = x_exact - x:\n");
            print_vector(res.e.data(), n, size, "e");
            std::printf("\n");
            print_norms("Error metrics", res.e, n);
        }

        std::printf("\nElapsed time: %.6f seconds\n", res.seconds);
    }

    void show_comparison(const std::vector<double> &a, const std::vector<double> &b,
                         const std::vector<double> &x_exact, int n, int size)
    {
        std::vector<run_result> results;
        for (int m = 0; m < METHOD_COUNT; m++)
        {
            std::printf("Running %s...\n", METHODS[m].name);
            results.push_back(run_method(METHODS[m], a, b, x_exact, n));
        }

        const bool cut = size > 0 && size < n - 1;
        const int shown = cut ? size : n;
        auto print_table = [&](const char *title, std::vector<double> run_result::*field) {
            std::printf("\n%s\n%7s", title, "i");
            for (int m = 0; m < METHOD_COUNT; m++)
                std::printf(" %17d", m + 1);
            std::printf("\n");
            auto print_line = [&](int i) {
                std::printf("%7d", i);
                for (const run_result &res : results)
                {
                    if (res.status == SOLVE_OK)
                        std::printf(" % 17.9e", (res.*field)[i]);
                    else
                        std::printf(" %17s", "singular");
                }
                std::printf("\n");
            };
            for (int i = 0; i < shown; i++)
                print_line(i);
            if (cut)
            {
                std::printf("%7s\n", "...");
                print_line(n - 1);
            }
        };

        std::printf("\nMethods:\n");
        for (int m = 0; m < METHOD_COUNT; m++)
            std::printf("  %d - %s\n", m + 1, METHODS[m].name);

        print_table("Solution x:", &run_result::x);
        print_table("Residual r = Ax - b:", &run_result::r);

        std::printf("\n%-29s %10s %13s %13s %13s %13s", "Method", "Time, s", "||r||_2", "||r||_1",
                    "||r||_inf", "mean|r|");
        if (!x_exact.empty())
            std::printf(" %13s", "||e||_inf");
        std::printf("\n");

        for (int m = 0; m < METHOD_COUNT; m++)
        {
            const run_result &res = results[m];
            std::printf("%-29s %10.4f", METHODS[m].name, res.seconds);
            if (res.status != SOLVE_OK)
            {
                std::printf("  method not applicable (zero pivot)\n");
                continue;
            }
            std::printf(" %13.5e %13.5e %13.5e %13.5e", euclid_norm(res.r.data(), n),
                        manhattan_norm(res.r.data(), n), chebyshev_norm(res.r.data(), n),
                        mean_abs_error(res.r.data(), n));
            if (!res.e.empty())
                std::printf(" %13.5e", chebyshev_norm(res.e.data(), n));
            std::printf("\n");
        }
    }
}

int main()
{
    std::printf("Solving a system of linear equations Ax = b\n\n");
    std::printf("Matrix init type:\n"
                "  1 - keyboard\n"
                "  2 - file (%s)\n"
                "  3 - random (exact solution x_i = (-1)^i)\n"
                "  4 - formula a_ij = 1/(1+i+j) (exact solution x_i = (-1)^i)\n",
                DATA_FILE);
    const int init_type = read_int("Your choice: ", 1, 4);

    int n = 0;
    std::vector<double> a, b, x_exact;

    if (init_type == 2)
    {
        const int code = fill_file(DATA_FILE, a, b, n);
        if (code != 0)
        {
            std::printf("Error reading '%s': %s\n", DATA_FILE, file_error_text(code));
            return 1;
        }
        std::printf("Read system of size n = %d from '%s'\n", n, DATA_FILE);
    }
    else
    {
        n = read_int("Enter matrix size n (for an n x n matrix): ", 1, MAX_N);
        a.assign(static_cast<std::size_t>(n) * n, 0.0);
        b.assign(n, 0.0);

        if (init_type == 1)
        {
            if (!fill_keyboard(a.data(), b.data(), n))
            {
                std::printf("Input closed before all numbers were entered.\n");
                return 1;
            }
        }
        else
        {
            if (init_type == 3)
                fill_random(a.data(), b.data(), n);
            else
                fill_formula(a.data(), b.data(), n);
            x_exact.assign(n, 0.0);
            make_exact_solution(x_exact.data(), n);
        }
    }

    int size = read_int("\nEnter the size of the matrix fragment to display: ", 1, n);
    std::printf("\nSource system:\n");
    print_system(a.data(), b.data(), n, size);

    while (true)
    {
        std::printf("\nSelect the method:\n");
        for (int m = 0; m < METHOD_COUNT; m++)
            std::printf("  %d - %s\n", m + 1, METHODS[m].name);
        std::printf("  %d - compare all methods on this system\n", METHOD_COUNT + 1);
        std::printf("  %d - change display size\n", METHOD_COUNT + 2);
        std::printf("  0 - exit\n");
        const int choice = read_int("Your choice: ", 0, METHOD_COUNT + 2);

        if (choice == 0)
            break;
        if (choice == METHOD_COUNT + 1)
            show_comparison(a, b, x_exact, n, size);
        else if (choice == METHOD_COUNT + 2)
            size = read_int("Enter the size of the matrix fragment to display: ", 1, n);
        else
        {
            const method_info &m = METHODS[choice - 1];
            show_single(m, run_method(m, a, b, x_exact, n), n, size);
        }
    }
    return 0;
}
