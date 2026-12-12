#include "runtime/session.h"
#include <windows.h>
#include <iostream>
#include <filesystem>
#include <stdexcept>

int run_cli(int argc, wchar_t** argv);

int wmain(int argc,wchar_t** argv) {
    const auto previous=GetConsoleOutputCP();
    if(previous) SetConsoleOutputCP(CP_UTF8);
    int result=1;
    try { result=run_cli(argc,argv); }
    catch(const std::exception& e) { std::cerr<<"DumbRunner: "<<e.what()<<'\n'; }
    if(previous) SetConsoleOutputCP(previous);
    return result;
}

#include "commands.h"
