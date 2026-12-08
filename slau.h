#ifndef SLAU_H_INCLUDED
#define SLAU_H_INCLUDED

#include <cstddef>
#include <string>
#include <vector>

constexpr double EPS = 1e-15;

constexpr int DEFAULT_PRINT = 7;

enum solve_status
{
    SOLVE_OK = 0,
    SOLVE_SINGULAR = 1
};

inline std::size_t idx(int i, int j, int n)
{
    return static_cast<std::size_t>(i) * n + j;
}

bool fill_keyboard(double *a, double *b, int n);

int fill_file(const std::string &file_name, std::vector<double> &a, std::vector<double> &b, int &n);

const char *file_error_text(int code);

void fill_random(double *a, double *b, int n);

void fill_formula(double *a, double *b, int n);

void make_exact_solution(double *x, int n);

void print_system(const double *a, const double *b, int n, int size);

void print_vector(const double *v, int n, int size, const char *name);

double pivot_eps(const double *a, int n);

int back_substitution(const double *a, const double *b, double *x, int n, double eps);

int gauss_no_pivot(double *a, double *b, double *x, int n);

int gauss_column_pivot(double *a, double *b, double *x, int n);

int gauss_row_pivot(double *a, double *b, double *x, int n);

int gauss_full_pivot(double *a, double *b, double *x, int n);

int gauss_full_pivot_indexed(double *a, double *b, double *x, int n);

int householder(double *a, double *b, double *x, int n);

void calc_residual(const double *a, const double *x, const double *b, double *r, int n);

void calc_error(const double *x_exact, const double *x, double *e, int n);

double euclid_norm(const double *v, int n);
double manhattan_norm(const double *v, int n);
double chebyshev_norm(const double *v, int n);
double mean_abs_error(const double *v, int n);
double max_abs(const double *v, int len);

#endif
