# Include after dr_core and DumbRunner have been declared (DR_MEDIA only).
if(DR_LINUX)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavformat>=62 libavcodec libavutil libswscale libswresample)
  target_sources(dr_core PRIVATE "${CMAKE_CURRENT_LIST_DIR}/media.cpp")
  target_compile_definitions(dr_core PUBLIC DR_MEDIA=1)
  target_link_libraries(dr_core PRIVATE PkgConfig::FFMPEG)
else()
  set(FFMPEG_ROOT "${PROJECT_SOURCE_DIR}/.tools/ffmpeg" CACHE PATH "FFmpeg 8.1 shared SDK")
  if(NOT EXISTS "${FFMPEG_ROOT}/include/libavformat/avformat.h")
    message(FATAL_ERROR "FFmpeg 8.1 SDK missing. Run scripts/setup-ffmpeg.ps1 or set FFMPEG_ROOT.")
  endif()
  target_sources(dr_core PRIVATE "${CMAKE_CURRENT_LIST_DIR}/media.cpp")
  target_compile_definitions(dr_core PUBLIC DR_MEDIA=1)
  target_include_directories(dr_core SYSTEM PRIVATE "${FFMPEG_ROOT}/include")
  set(dr_media_files)
  foreach(dll avformat-62 avcodec-62 avutil-60 swscale-9 swresample-6)
    string(REGEX REPLACE "-[0-9]+$" "" lib "${dll}")
    target_link_libraries(dr_core PRIVATE "${FFMPEG_ROOT}/lib/${lib}.lib")
    list(APPEND dr_media_files "${FFMPEG_ROOT}/bin/${dll}.dll")
  endforeach()
  add_custom_target(dr_media_runtime
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:DumbRunner>"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${dr_media_files} "$<TARGET_FILE_DIR:DumbRunner>"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${FFMPEG_ROOT}/LICENSE.txt"
      "$<TARGET_FILE_DIR:DumbRunner>/FFmpeg-LICENSE.txt"
    VERBATIM)
  add_dependencies(dr_core dr_media_runtime)
endif()

if(BUILD_TESTING)
  add_executable(media_test "${CMAKE_CURRENT_LIST_DIR}/../../tests/media_test.cpp")
  target_link_libraries(media_test PRIVATE dr_core)
  add_test(NAME media COMMAND media_test)
  if(DR_LINUX)
    find_program(ffmpeg ffmpeg)
    set(codec libx264 -bf 0)
  else()
    set(ffmpeg "${FFMPEG_ROOT}/bin/ffmpeg.exe")
    set(codec libopenh264)
  endif()
  if(EXISTS "${ffmpeg}")
    # VFR, an 800 ms delayed tone, a scene cut, and a non-symmetric image
    # for verifying the direction of rotation. Disable x264 B-frame reordering
    # to preserve the final VFR timestamp on stream copy.
    add_test(NAME media_encode COMMAND "${ffmpeg}" -v error -y
      -f lavfi -i "color=red:s=96x64:r=10:d=3,drawbox=x=48:w=48:h=64:c=blue:t=fill,drawbox=w=96:h=64:c=yellow:t=fill:enable='gte(t,1.8)',select='lt(t,1.5)+not(mod(n,3))'"
      -itsoffset 0.8 -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=1"
      -fps_mode vfr -c:v ${codec} -b:v 300k -c:a aac media_sample.mp4)
    add_test(NAME media_rotate COMMAND "${ffmpeg}" -v error -y -display_rotation 90
      -i media_sample.mp4 -c copy media_rotated.mp4 -an -c:v copy media_silent.mp4
      -frames:v 1 media_still.png -frames:v 1 -pix_fmt yuvj444p media_still.jpg)
    add_test(NAME media_decode COMMAND media_test --fixtures)
    set_tests_properties(media_encode PROPERTIES FIXTURES_SETUP media_source)
    set_tests_properties(media_rotate PROPERTIES FIXTURES_REQUIRED media_source FIXTURES_SETUP media_files)
    set_tests_properties(media_decode PROPERTIES FIXTURES_REQUIRED media_files)
  endif()
endif()
