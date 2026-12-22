#include "runtime/session.h"
#ifdef _WIN32
#include <windows.h>
#endif
#include <iostream>
#include <filesystem>
#include <stdexcept>

#include "commands.h"

#ifdef _WIN32

int wmain(int argc,wchar_t** argv) {
    const auto previous=GetConsoleOutputCP();
    if(previous) SetConsoleOutputCP(CP_UTF8);
#else
int main(int argc,char** argv) {
#endif
    int result=1;
    try { result=run_cli(argc,argv); }
    catch(const std::exception& e) { std::cerr<<"DumbRunner: "<<e.what()<<'\n'; }
#ifdef _WIN32
    if(previous) SetConsoleOutputCP(previous);
#endif
    return result;
}
