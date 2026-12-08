/**
 * @file slau.cpp
 * @brief Реализация методов решения СЛАУ и вспомогательных функций.
 */
#include "slau.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>


namespace
{
    bool read_double(double &value, const char *what, int i, int j)
    {
        while (true)
        {
            if (std::cin >> value)
                return true;
            if (std::cin.eof())
                return false;
            std::cin.clear();
            std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
            if (j >= 0)
                std::printf("Wrong number. Re-enter %s[%d][%d] and the rest of the line: ", what, i, j);
            else
                std::printf("Wrong number. Re-enter %s[%d] and the rest of the line: ", what, i);
        }
    }

   
    void make_rhs(const double *a, double *b, int n)
    {
        for (int i = 0; i < n; i++)
        {
            const double *row = a + idx(i, 0, n);
            double sum = 0.0;
            for (int j = 0; j < n; j++)
                sum += (j % 2 ? -row[j] : row[j]);
            b[i] = sum;
        }
    }
}

double pivot_eps(const double *a, int n)
{
    return EPS * max_abs(a, n * n);
}



bool fill_keyboard(double *a, double *b, int n)
{
    std::printf("Enter matrix A (%d x %d), row by row:\n", n, n);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            if (!read_double(a[idx(i, j, n)], "a", i, j))
                return false;

    std::printf("Enter vector b (%d numbers):\n", n);
    for (int i = 0; i < n; i++)
        if (!read_double(b[i], "b", i, -1))
            return false;
    return true;
}

int fill_file(const std::string &file_name, std::vector<double> &a, std::vector<double> &b, int &n)
{
    
    std::ifstream in(file_name);
    if (!in)
        return 1;
    if (!(in >> n) || n <= 0)
        return 2;

    a.assign(static_cast<std::size_t>(n) * n, 0.0);
    b.assign(n, 0.0);
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
            if (!(in >> a[idx(i, j, n)]))
                return 3;
        if (!(in >> b[i]))
            return 3;
    }
    return 0;
}

const char *file_error_text(int code)
{
    switch (code)
    {
    case 0: return "ok";
    case 1: return "can't open file";
    case 2: return "wrong matrix size in file";
    case 3: return "not enough numbers in file (or a non-numeric value)";
    default: return "unknown error";
    }
}

void fill_random(double *a, double *b, int n)
{
    
    static std::mt19937 gen(static_cast<unsigned>(std::time(nullptr)));
    std::uniform_real_distribution<double> dist(-10.0, 10.0);

    for (int i = 0; i < n * n; i++)
        a[i] = dist(gen);
    make_rhs(a, b, n);
}

void fill_formula(double *a, double *b, int n)
{
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            a[idx(i, j, n)] = 1.0 / (1.0 + i + j);
    make_rhs(a, b, n);
}

void make_exact_solution(double *x, int n)
{
    for (int i = 0; i < n; i++)
        x[i] = (i % 2 ? -1.0 : 1.0);
}


namespace
{
    void print_row(const double *a, const double *b, int n, int i, int cols, bool cut)
    {
        const double *row = a + idx(i, 0, n);
        for (int j = 0; j < cols; j++)
            std::printf(" %10.4f", row[j]);
        if (cut)
            std::printf("    ... %10.4f", row[n - 1]);  
        std::printf("  | %12.4f\n", b[i]);
    }
}

void print_system(const double *a, const double *b, int n, int size)
{
    const bool cut = size > 0 && size < n - 1;   
    const int cols = cut ? size : n;

    const int width_a = cols * 11 + (cut ? 15 : 0);
    std::printf("%*s%*s%*s\n", width_a / 2 + 1, "A", width_a - width_a / 2 + 1, "", 10, "b");

    for (int i = 0; i < cols; i++)
        print_row(a, b, n, i, cols, cut);

    if (cut)
    {
        for (int j = 0; j < width_a + 17; j++)
            std::putchar('.');
        std::putchar('\n');
        print_row(a, b, n, n - 1, cols, cut);    
    }
}

void print_vector(const double *v, int n, int size, const char *name)
{
    const bool cut = size > 0 && size < n - 1;
    const int shown = cut ? size : n;
    for (int i = 0; i < shown; i++)
        std::printf("  %s[%d] = % .10e\n", name, i, v[i]);
    if (cut)
    {
        std::printf("  ...\n");
        std::printf("  %s[%d] = % .10e\n", name, n - 1, v[n - 1]);
    }
}


int back_substitution(const double *a, const double *b, double *x, int n, double eps)
{
    for (int i = n - 1; i >= 0; i--)
    {
        const double *row = a + idx(i, 0, n);
        if (std::fabs(row[i]) <= eps)
            return SOLVE_SINGULAR;
        double sum = b[i];
        for (int j = i + 1; j < n; j++)
            sum -= row[j] * x[j];
        x[i] = sum / row[i];
    }
    return SOLVE_OK;
}


int householder(double *a, double *b, double *x, int n)
{
    const double eps = pivot_eps(a, n);
    std::vector<double> v(n), w(n);

    for (int k = 0; k < n - 1; k++)
    {
        double norm2 = 0.0;
        for (int i = k; i < n; i++)
            norm2 += a[idx(i, k, n)] * a[idx(i, k, n)];
        const double norm = std::sqrt(norm2);
        if (norm <= eps)
            return SOLVE_SINGULAR;            

        
        const double a_kk = a[idx(k, k, n)];
        const double alpha = (a_kk > 0.0) ? -norm : norm;
        for (int i = k; i < n; i++)
            v[i] = a[idx(i, k, n)];
        v[k] -= alpha;
        const double v_norm2 = norm2 - a_kk * a_kk + v[k] * v[k];   
        if (v_norm2 == 0.0)
            continue;                           
        const double beta = 2.0 / v_norm2;      

      
        std::fill(w.begin() + k + 1, w.end(), 0.0);
        for (int i = k; i < n; i++)
        {
            const double *row = a + idx(i, 0, n);
            const double vi = v[i];
            for (int j = k + 1; j < n; j++)
                w[j] += vi * row[j];
        }
        for (int i = k; i < n; i++)
        {
            double *row = a + idx(i, 0, n);
            const double f = beta * v[i];
            for (int j = k + 1; j < n; j++)
                row[j] -= f * w[j];
        }

        a[idx(k, k, n)] = alpha;
        for (int i = k + 1; i < n; i++)
            a[idx(i, k, n)] = 0.0;

        double s = 0.0;
        for (int i = k; i < n; i++)
            s += v[i] * b[i];
        s *= beta;
        for (int i = k; i < n; i++)
            b[i] -= s * v[i];
    }

    return back_substitution(a, b, x, n, eps);
}


void calc_residual(const double *a, const double *x, const double *b, double *r, int n)
{
    for (int i = 0; i < n; i++)
    {
        const double *row = a + idx(i, 0, n);
        double sum = 0.0;
        for (int j = 0; j < n; j++)
            sum += row[j] * x[j];
        r[i] = sum - b[i];
    }
}

void calc_error(const double *x_exact, const double *x, double *e, int n)
{
    for (int i = 0; i < n; i++)
        e[i] = x_exact[i] - x[i];
}

double euclid_norm(const double *v, int n)
{
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += v[i] * v[i];
    return std::sqrt(sum);
}

double manhattan_norm(const double *v, int n)
{
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += std::fabs(v[i]);
    return sum;
}

double chebyshev_norm(const double *v, int n)
{
    return max_abs(v, n);
}

double mean_abs_error(const double *v, int n)
{
    return manhattan_norm(v, n) / n;
}

double max_abs(const double *v, int len)
{
    double m = 0.0;
    for (int i = 0; i < len; i++)
        m = std::max(m, std::fabs(v[i]));
    return m;
}
